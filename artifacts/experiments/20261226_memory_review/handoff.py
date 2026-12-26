"""Change one internal comparison or one answer. Both legal histories remain intact up to the decision."""

import sys, json, gc
import torch
import torch.nn.functional as F
import numpy as np
from maze_cpu import D, R, MO, EX, DATA, net, note
from cue_design import PICK, data, Z
from consistent import episode
from route_probe import past_at_each
from template import picture


def earlier(mo, agent, st, s, mem):
    cache = []
    layers = {id(b.attn.qkv): b for b in mo.layers if b.temporal}

    def listen(mod, x, y):
        b = layers[id(mod)]
        _, key, val = (v.transpose(-3, -2) for v in y.unflatten(-1, (3, b.attn.H, b.attn.hd)).unbind(-3))
        cache.append((b.attn.kn(key), val))

    handles = [b.attn.qkv.register_forward_hook(listen) for b in layers.values()]
    mo.remember = lambda *a, **kw: mem
    try:
        score = mo(agent.fields, st, s)[0][0]
    finally:
        for h in handles:
            h.remove()
        del mo.remember
    assert len(cache) == 2
    return score, past_at_each(cache, mo.window)


def intervene(net0, ev, st, m, i, window, xy, colours, labels, mask, cue, role):
    model, cfg, agent = net0
    mo, f = agent.motor, agent.fields
    win = EX.Window(model, cfg, ev, st, 0, window)
    mem, draw = win.memories(agent, 0, True)
    k, v, bulk = mem
    lane, row, cell, ok = draw
    n = win.seen.row.flatten()
    assert torch.all((row < n[:, None]) | ~ok)
    obs, prev = earlier(mo, agent, st, win.seen, mem)
    ref = np.load(R / f"{'probe' if role == 'own' else 'legal'}2_{i}_{window}.npz")
    expected = torch.tensor(ref["own" if role == "own" else "alt"])
    torch.testing.assert_close(obs, expected, rtol=1e-5, atol=1e-5)
    # Keep only decisions in the comparison. The single-frame replay includes all earlier temporal inputs.
    idx = np.flatnonzero(mask)
    t = idx + window
    current = MO.Seen(**MO.each(win.seen.__dict__, lambda w: w[:, idx].transpose(0, 1)))
    prev = [tuple(val[idx] for val in z) for z in prev]
    k, v, bulk = k[idx], v[idx], bulk[idx]
    ob = torch.as_tensor(labels)[(row[idx] - 8).clamp(min=0), cell[idx]]
    c0 = cue[t]
    c1 = m["goal" if role == "alt" else "other"][t]
    assert np.all(c0 != c1)
    targets = torch.tensor(np.stack([c0, c1], 1)).long()
    good = torch.tensor(np.array(ok[idx].numpy()), dtype=torch.bool)
    means = F.pad(((ob[:, :, None] == 1 + targets[:, None, :]) & good[:, :, None]).float(), (0, 0, 1, 0))
    rgb = torch.as_tensor(colours).float()
    template = f.part("look", picture(model, rgb)).float()
    assert f.views == 2
    L = 2 * f.kt
    H = mo.asks["0"].question.H
    T = 2 * mo.T
    assert H == 4 and T == 16
    masks = means.bool()
    assigned = template[targets]
    selection = {}
    manual = {}
    scores = {}
    q0 = []
    origin = []
    index = torch.arange(len(t))[:, None]
    heads = torch.arange(T)[None, :]
    requests = list(mo.asks.values())
    info = {}
    mo.remember = lambda *a, **kw: (k, v, bulk)

    def condition(name, mode, side):
        tt = assigned[:, side]
        # Pick one actual offered row and pass only the contents already in v.
        matches = torch.einsum("nd,ned->ne", tt.float(), k[:, :, :L].float())
        loc = matches.masked_fill(~masks[:, :, side], -torch.inf).argmax(1)
        covered = masks[:, :, side].any(1)
        vals = v[torch.arange(len(t)), loc].float()
        vec = tt.reshape(len(t), 1, 2, f.kt)
        mems = []
        changes = []

        def override(module, args):
            assert first_idx is not None
            zz = args[0]
            view = zz.view(len(t), T, H, MO.WIDTH)
            if name == "own":
                origin.append(view[index, heads, first_idx].clone())
            elif mode == "answer":
                x = view.clone()
                replacement = vals[:, None].expand(-1, T, -1)
                x[index, heads, first_idx] = torch.where(
                    covered[:, None, None], replacement, view[index, heads, first_idx]
                ).to(x.dtype)
                return (x.view_as(zz),)
            elif mode == "self":
                x = view.clone()
                x[index, heads, first_idx] = origin[0]
                return (x.view_as(zz),)

        first_idx = selection.get("primary")
        originals = [r.pose for r in requests]

        def change(j, fn):
            def pose(*args):
                nonlocal first_idx
                q = fn(*args)
                norms = q[:, :, :L].reshape(len(t), T * H, 2, f.kt).norm(dim=-1)
                if not j and name == "own":
                    first_idx = norms.sum(-1).reshape(len(t), T, H).argmax(-1)
                    selection["primary"] = first_idx
                if mode == "orientation":
                    q = q.clone()
                    q[:, :, :L] = (norms[..., None] * vec).flatten(-2).to(q.dtype)
                elif mode == "strong" and j == 0:
                    q = q.clone()
                    idx0 = heads * H + first_idx
                    q[index, idx0, :L] = (tt[:, None] * 32.0).expand(-1, T, -1).to(q.dtype)
                qt = q.to(k.dtype).float()
                if name == "own":
                    q0.append(qt)
                changes.append(
                    (qt - q0[j]).flatten(1).norm(dim=-1) / q0[j].flatten(1).norm(dim=-1).clamp_min(1.0e-8)
                )
                prob = []
                for a in range(0, len(t), 6):
                    sl = slice(a, a + 6)
                    prob.append((qt[sl] @ k[sl].float().mT).softmax(-1) @ means[sl])
                att = torch.cat(prob).reshape(len(t), T, H, 2)
                selected = att[index, heads, first_idx].mean(1)
                mems.append(torch.cat([selected, att.mean((1, 2)), att.flatten(1, 2).amax(1)], -1))
                return q

            return pose

        for j, r in enumerate(requests):
            r.pose = change(j, originals[j])
        hook = requests[0].back.register_forward_pre_hook(override)
        try:
            scores[name] = mo(f, st, current, prev)[0][:, 0].float()
        finally:
            hook.remove()
            for r in requests:
                del r.pose
        info[name] = torch.stack(mems, 1)
        manual[name] = torch.stack(changes, 1)

    try:
        condition("own", "native", 0)
        match = obs[idx]
        diff = (scores["own"] - match).abs().max()
        same = (scores["own"].argmax(1) == match.argmax(1)).float().mean()
        assert diff < 0.03 and same > 0.97, (diff, same)
        condition("self", "self", 0)
        torch.testing.assert_close(scores["self"], scores["own"], rtol=0, atol=0)
        for mode in ["orientation", "strong", "answer"]:
            for side in [0, 1]:
                condition(mode + str(side), mode, side)
    finally:
        del mo.remember
    return dict(
        i=np.full(len(t), i),
        t=t,
        score=torch.stack(list(scores.values()), 1).numpy(),
        names=list(scores),
        support=masks.sum(1).numpy(),
        question=torch.stack(list(manual.values()), 1).numpy(),
        mass=torch.stack(list(info.values()), 1).numpy(),
        agreement=(match.argmax(1) == scores["own"].argmax(1)).numpy(),
        difference=(scores["own"] - match).abs().amax(-1).numpy(),
        cmd=m["goalcmd" if role == "own" else "altcmd"][t],
        other=m["altcmd" if role == "own" else "goalcmd"][t],
    )


@torch.no_grad()
def main():
    net0 = net(2)
    plan = np.load(D / "legal.npz")
    meta = json.loads((D / "legal.json").read_text())
    roles = [x for x in ("own", "alt") if x in sys.argv] or ["own", "alt"]
    for u in PICK:
        i = int(u)
        if not meta[str(i)]["count"]:
            continue
        m, frames, labels, loc, colors = data(i)
        modes = {
            "own": (np.r_[m["goal"], m["goal"][-1]], np.r_[0.0, Z["reward"][i]].astype(np.float32)),
            "alt": (plan[f"{i}_sequence"].astype(int), plan[f"{i}_rewards"]),
        }
        for role in roles:
            ev = st = None
            tested = 0
            for a in frames:
                schedule = R / f"legal1_{i}_{a}.npz"
                if not schedule.exists():
                    continue
                mask = np.load(schedule)["strict"]
                if not mask.any():
                    continue
                tested += int(mask.sum())
                dest = R / f"handoff_{role}_{i}_{a}.npz"
                if dest.exists():
                    continue
                if ev is None:
                    ev, st = episode(i, *net0[:2], *modes[role])
                val = intervene(net0, ev, st, m, i, int(a), loc, colors, labels, mask, modes[role][0], role)
                assert len(val["i"]) == int(mask.sum())
                note("handoff", role, i, a, tested, val["difference"].max())
                with dest.with_suffix(".part").open("wb") as f:
                    np.savez_compressed(f, **val)
                dest.with_suffix(".part").replace(dest)
            assert tested == meta[str(i)]["count"]
            del ev, st
            gc.collect()
        if "smoke" in sys.argv:
            break
    assert not torch.cuda.is_initialized()


if __name__ == "__main__":
    main()
