"""Selective edits to the earlier paid occurrence of the currently requested object. CPU only."""

import torch
import torch.nn.functional as F
import numpy as np
import json, copy, gc
from maze_cpu import D, R, EX, MO, net, note, prep
from cue_design import Z
from route_probe import telemetry


def evaluate(arr, idx, item):
    model, cfg, agent = arr
    m = agent.motor
    f = agent.fields
    observed = np.asarray(item["event"])
    valid = observed >= 0
    here = np.unique(observed[valid])
    assert len(here) == 1
    prev = int(here[0])
    a = int(item["a"])
    assert 25 <= prev and prev + 25 <= a and Z["reward"][idx, prev] == 1
    frames = a + np.arange(64)
    assert (Z["goal"][idx, frames[valid]] == Z["goal"][idx, prev]).all()
    ev, st, ep = prep(idx, model, cfg)
    win = EX.Window(model, cfg, ev, st, 0, a)
    seen = win.seen
    mem, draw = win.memories(agent, 0, True)
    k, v, bulk = mem
    lane, row, cell, ok = draw

    def act(measure=False):
        m.remember = lambda *a, **kw: mem
        questions = [] if measure else None
        try:
            score = m(f, st, seen, asked=questions)[0][0].numpy()
        finally:
            del m.remember
        return score, questions

    truth, queries = act(True)
    native = EX.answer(agent, win).numpy()
    np.testing.assert_allclose(native, truth, rtol=0, atol=0)
    t = row - 8
    assert (t[ok] >= 0).all() and (t[ok] < (torch.tensor(frames)[:, None].expand_as(t))[ok]).all()
    delta = t - prev
    masks = {
        "event": (delta >= 0) & (delta <= 1),
        "before": (delta >= -2) & (delta < 0),
        "after": (delta >= 2) & (delta <= 3),
        "span": delta.abs() <= 4,
        "before_span": (delta + 20).abs() <= 4,
        "after_span": (delta - 20).abs() <= 4,
        "past": (seen.row.flatten()[:, None] - row) > 64,
        "all": ok,
    }
    masks = {n: s & ok for n, s in masks.items()}
    fact = torch.stack(list(masks.values()), -1).float()
    mass = telemetry(queries[:-1], k, F.pad(fact, (0, 0, 1, 0)))
    ans = {"intact": truth}
    visible = k[:, 1:, m.D + 1]
    prev_mask = visible.clone()
    for label, q in masks.items():
        visible[q] = -1e4
        ans[label] = act()[0]
        visible.copy_(prev_mask)
    # Change just the explicit two fields attached to the earlier event on the requested row.
    stop = int(seen.row.max())
    codes, there = st.split(f, slice(0, stop))
    begin = st.look.shape[-1] + st.sharp.shape[-1]
    assert all(there[n][0, 8 + prev].item() for n in ("came", "surprised"))
    for name, parts in (
        ("signals", ["came", "surprised"]),
        ("command", ["command"]),
        ("instruction", ["told"]),
        ("state", ["belief"]),
    ):
        mask = masks["event"] if name != "signals" else (delta == 0) & ok
        hidden = dict(there)
        for field in parts:
            hidden[field] = torch.zeros_like(hidden[field])
        whole = m.whole(f.whole(codes, hidden))
        sel = slice(begin, begin + whole.size(-1))
        payload = v[:, 1:, sel]
        old = payload[mask].clone()
        payload[mask] = whole[0, row[mask]].to(v.dtype)
        saved = []
        for field in parts:
            j = list(f.moments).index(field)
            size = f.views * f.km
            key = k[:, 1:, slice(f.T + j * size, f.T + (j + 1) * size)]
            saved.append((key, key[mask].clone()))
            key[mask] = 0
        ans[name] = act()[0]
        payload[mask] = old
        for key, old in saved:
            key[mask] = old
    np.testing.assert_allclose(truth, act()[0], rtol=0, atol=0)
    # Remove one first-round head in the post-look action token. All other responses are intact.
    for h in range(4):

        def withhold(_m, args, head=h):
            curr = args[0]
            v0 = curr.clone().view(len(frames), 2, 8, 4, MO.WIDTH)
            v0[:, 1, 0, head] = 0.0
            return (v0.view_as(curr),)

        hook = m.asks["0"].back.register_forward_pre_hook(withhold)
        try:
            ans[f"head_{h}"] = act()[0]
        finally:
            hook.remove()
    np.testing.assert_allclose(truth, act()[0], rtol=0, atol=0)
    return dict(
        time=frames,
        idx=idx,
        prev=prev,
        valid=valid,
        labels=Z["teacher"][idx, frames],
        masknames=list(masks),
        offered=fact.sum(1).numpy(),
        mass=mass,
        logits=np.stack(list(ans.values()), 1),
        names=list(ans),
    )


@torch.no_grad()
def main():
    arr = net(2)
    design = json.load(open(D / "grounded_goal.json"))["choices"]
    for i, item in design.items():
        dest = R / f"paid_maze_{i}.npz"
        if dest.exists():
            continue
        data = evaluate(arr, int(i), item)
        with dest.with_suffix(".part").open("wb") as fp:
            np.savez_compressed(fp, **data)
        dest.with_suffix(".part").replace(dest)
        gc.collect()
        note("goal", i, "decisions", int(data["valid"].sum()))
    assert not torch.cuda.is_initialized()


if __name__ == "__main__":
    main()
