"""Counterfactual current-cue probes on the actual learned pilot. CPU, one thread, causal history.
Heavy activations are discarded after each window. No evaluation labels reach the factual network.
"""

import sys, copy, os, gc
import numpy as np
import torch
import torch.nn.functional as F
from maze_cpu import D, R, M, MO, EX, net, prep, note, check
from cue_design import data, PICK


def counterfactual_belief(model, record, colors, prior, ref):
    """Run the same 64-step chunk once per changed instant. Read exactly that instant only."""
    args, kw = record
    x, c, s = args
    assert x.shape[:2] == (1, 128)
    delta = F.linear(colors.float() - prior.float(), model.belief.outcome_in.weight[:, -3:])
    outs = []
    for j in range(0, 64, 8):
        start = torch.arange(j, j + 8)
        batch = x.expand(8, -1, -1).clone()
        batch[torch.arange(8), 2 * start] += delta[start]
        y, _ = model.belief(
            batch,
            M.carry_rows(c, torch.zeros(8, dtype=torch.long)),
            s.expand(8, -1),
            fresh=kw["fresh"].expand(8, -1),
        )
        outs.append(y[torch.arange(8), 2 * start].float())
    return torch.cat(outs)


def past_at_each(cache, w):
    history = []
    for k, v in cache:
        terms = []
        for z in (k, v):
            y = torch.cat([z.new_zeros(w, *z.shape[2:]), z[0]], 0)
            index = torch.arange(64)[:, None] + torch.arange(w)
            terms.append(y[index])
        history.append(tuple(terms))
    return history


def telemetry(queries, k, fact):
    # Exact dot product of the bfloat16 inputs accumulated in FP32, as in the model.
    answers = []
    for q in queries:
        out = []
        for l in range(0, len(q), 8):
            z = slice(l, l + 8)
            w = (q[z].float() @ k[z].float().mT).softmax(-1)
            out.append(w @ fact[z])
        answers.append(torch.cat(out))
    return torch.stack(answers, 1).cpu().numpy()


def measure(model, cfg, motor, ev, st, rec, m, labels, where, colours, a, detail, first=False):
    win = EX.Window(model, cfg, ev, st, 0, int(a))
    seen = win.seen
    mem, drawn = win.memories(motor, 0, True)
    k, v, bulk = mem
    lane, row, cell, ok = drawn
    n = seen.row.flatten()
    assert torch.all((row < n[:, None]) | ~ok)
    tf = (row - 8).clamp(min=0)
    points = st.point[0, row, cell]
    ix = np.arange(a, a + 64)
    bg = m["goal"][ix]
    alt = m["other"][ix]
    goal, other = (torch.tensor(q)[:, None] for q in (bg, alt))
    side = torch.as_tensor(labels)[tf, cell]
    coord = torch.tensor(where).float()
    ball = (
        lambda t: ((points[:, :, :2] - coord[t]).norm(dim=2) < 0.62)
        & (points[:, :, 2] > 0.08)
        & (points[:, :, 3] < 95.0)
    )
    near, othernear = ball(goal), ball(other)
    has = (side == 1 + goal) & ok
    otherhas = (side == 1 + other) & ok
    probed = seen.row.flatten()[:, None] - row
    past = probed > 64
    facts = torch.stack(
        [
            ok,
            has,
            otherhas,
            ok & near,
            ok & othernear,
            ok & past,
            ok & past & has,
            ok & past & otherhas,
            ok & (points[:, :, :2] - coord[goal]).norm(dim=2).lt(2),
            ok & (points[:, :, :2] - coord[other]).norm(dim=2).lt(2),
        ],
        -1,
    ).float()
    facts = torch.cat([facts, points[:, :, :2].float() * ok[..., None], tf[..., None].float() * ok[..., None]], -1)
    offered_count = facts.sum(1)
    offered = facts.sum(1) / ok.sum(1, keepdim=True).clamp_min(1)
    facts = F.pad(facts, (0, 0, 1, 0))
    mo = motor.motor
    cache = []
    hooks = []

    def listen(mod, x, y):
        # For the qkv that enters the motor's own temporal window, capture the unrotated normalized key and the value.
        b = layers[id(mod)]
        _, key, val = (z.transpose(-3, -2) for z in y.unflatten(-1, (3, b.attn.H, b.attn.hd)).unbind(-3))
        cache.append((b.attn.kn(key), val))

    layers = {id(b.attn.qkv): b for b in mo.layers if b.temporal}
    for b in layers.values():
        hooks.append(b.attn.qkv.register_forward_hook(listen))

    def act(s, key=k, val=v, prev=None, introspect=False):
        asked = [] if introspect else None
        mo.remember = lambda *q, **x: (key, val, bulk)
        try:
            logits, guess, _ = mo(motor.fields, st, s, prev, asked=asked)
        finally:
            del mo.remember
        return logits.view(64, -1), guess.view(64, -1), asked

    x, y, asked = act(seen, introspect=True)
    for h in hooks:
        h.remove()
    assert len(cache) == 2 and asked[-1] is k
    factual = telemetry(asked[:-1], k, facts)
    earlier = past_at_each(cache, mo.window)
    one = MO.Seen(**MO.each(seen.__dict__, lambda v: v.transpose(0, 1)))
    swapped = copy.copy(one)
    swapped.codes = dict(one.codes)
    c1, c2 = (torch.as_tensor(colours)[q] for q in (bg, alt))
    torch.testing.assert_close(one.codes["told"][:, 0].float(), c1.float(), atol=0.001, rtol=0.001)
    if first:
        y0 = counterfactual_belief(model, rec, c1, c1, one.after[:, 0])
        err = float((y0 - one.after[:, 0]).abs().max())
        note("diagonal prior error", err)
        assert err < 0.002
        replay, pre, _ = act(one, prev=earlier)
        diff = float((replay - x).abs().max())
        note("matched motor replay", diff, "action changes", int((replay.argmax(1) != x.argmax(1)).sum()))
        assert diff < 0.05 and (replay.argmax(1) == x.argmax(1)).float().mean() > 0.98
    swapped.codes["told"] = c2[:, None].to(one.codes["told"].dtype)
    swapped.after = counterfactual_belief(model, rec, c2, c1, one.after[:, 0])[:, None]
    xa, ya, asked_alt = act(swapped, prev=earlier, introspect=True)
    changed = telemetry(asked_alt[:-1], k, facts)
    note("paired", a, "factual target mass", round(float(factual[:, :, :, 1].mean()), 5))
    out = {q: z[ix] for q, z in m.items()}
    out.update(
        eligible_count=offered_count.numpy(),
        offered=offered.numpy(),
        attention=factual,
        swap_attention=changed,
        own=x.numpy(),
        swapped=xa.numpy(),
        before=y.numpy(),
        before_swap=ya.numpy(),
        xy=where[bg],
        new_xy=where[alt],
    )

    # Rebuild the exact original conditions once to check reference stability.
    def denied(mask):
        old = k[:, 1:, mo.D + 1].clone()
        k[:, 1:, mo.D + 1][mask] = -1e4
        try:
            return act(seen)[0].numpy()
        finally:
            k[:, 1:, mo.D + 1] = old

    out["recent"] = denied(past)
    out["empty"] = denied(torch.ones_like(past))
    if first:
        yy = EX.answer(motor, win)
        torch.testing.assert_close(x, yy, atol=0.001, rtol=1.0e-4)
        note("native call parity", float((yy - x).abs().max()))
    # Key-only, value-only, and complete local blanks. Do not recompute the world or its indirect evidence.
    if detail:
        f = motor.fields
        nlook = st.look.shape[-1]
        nsharp = st.sharp.shape[-1]
        stop = int(n.max())
        codes, there = st.split(f, slice(0, stop))
        groups = EX.groups(f, "motor")
        cases = [("look", ["look"]), ("told", ["told"]), ("command", ["command"])]
        if "came" in groups:
            cases += [("consequence", ["came", "surprised"]), ("broken", ["broken"])]
        for tag, parts in cases:
            if tag == "look":
                proj = slice(0, nlook)
                newvalue = None
                method = slice(0, 2 * f.kt)
            else:
                behind = dict(there)
                for fld in parts:
                    behind[fld] = torch.zeros_like(behind[fld])
                whole = mo.whole(f.whole(codes, behind))
                proj = slice(nlook + nsharp, nlook + nsharp + whole.shape[-1])
                newvalue = whole[0, row].to(v.dtype)
                offsets = [list(f.moments).index(name) for name in parts]
                assert len(offsets) == 1 or offsets[1] == offsets[0] + 1
                method = slice(f.T + offsets[0] * f.views * f.km, f.T + (offsets[-1] + 1) * f.views * f.km)
            # Zeros in the field's contribution to the score, all other match scales unchanged.
            copy_key = k[:, 1:, method].clone()
            k[:, 1:, method] = 0
            out[tag + "_key"] = act(seen)[0].numpy()
            saved = v[:, 1:, proj].clone()
            v[:, 1:, proj] = newvalue if newvalue is not None else 0
            out[tag + "_both"] = act(seen)[0].numpy()
            k[:, 1:, method] = copy_key
            out[tag + "_value"] = act(seen)[0].numpy()
            v[:, 1:, proj] = saved
            del saved, copy_key, newvalue
            note("field", a, tag)
    return out


def member(world, idx, epoch, trial=False):
    model, cfg, motor = world
    m, windows, lab, loc, colours = data(idx)
    recording = {}
    ticks = []

    def capture(mod, args, kw):
        current = len(ticks) * 64
        ticks.append(current)
        if current in windows:
            recording[current] = (args, kw)

    hook = model.belief.register_forward_pre_hook(capture, with_kwargs=True)
    ev, st, _ = prep(idx, model, cfg)
    hook.remove()
    assert set(recording) == set(windows.tolist())
    for j, a in enumerate(windows):
        dest = R / f"probe{epoch}_{idx}_{a}.npz"
        if dest.exists() and not trial:
            continue
        result = measure(
            model, cfg, motor, ev, st, recording[int(a)], m, lab, loc, colours, int(a), detail=j == 0, first=j == 0
        )
        with dest.with_suffix(".part").open("wb") as fp:
            np.savez_compressed(fp, **result)
        dest.with_suffix(".part").replace(dest)
        del result
        gc.collect()
        note("window done", idx, j, a)
        if trial:
            break
    assert not torch.cuda.is_initialized()


@torch.no_grad()
def main():
    k = int(sys.argv[1])
    trial = "check" in sys.argv
    check()
    w = net(k)
    for ix in PICK:
        if len(list(R.glob(f"probe{k}_{ix}_*.npz"))) == 2 and not trial:
            continue
        member(w, int(ix), k, trial)
        gc.collect()
        if trial:
            break
    note("finished")


if __name__ == "__main__":
    main()
