"""Frozen intervention. Switch the command across depth/time on actual open-vs-blocked and open-vs-open forks."""

import sys
import time
import json
import numpy as np
import torch
from .lib import OUT, PARTS, old, live, T, M, D, save, combine, init
from .action import observe, inputs
from .probe import register, Tap
from .head import load
from .dream import later


def physical(w, src, dst, action, other, fix, key, layers=9, passes=4, early_only=False):
    # A trial contains no current place read. Only the split of command
    # information changes. The action-conditional belief is part of each input.
    gen = torch.Generator(device=w.device).manual_seed(key)
    den = w.den
    n = len(action)
    p, v = (torch.randn((n, 1, *w.shape[i]), device=w.device, generator=gen) for i in (0, 2))
    g = p.new_zeros(n, 1, *w.shape[1])
    clamp = w.cfg["perception"]["periphery"]["tanh_clamp"]
    ladder, e, d = M.shortcut_ladder(w.cfg)
    a0, a1 = inputs(w, src), inputs(w, dst)
    ids = []
    for i, (s, t) in enumerate(ladder):
        code = torch.full_like(action, M.shortcut_code(s, e, den.k_max))
        boundary = layers if i < passes else -1
        ca, cb = den.conds(code, action), den.conds(code, other)
        x, ang = den.embed((p, g, v), a0 if boundary >= 0 else a1, fix)
        j = 0
        angle = torch.full((n, 1, 1), float(src.cache["t"]), device=w.device) * den.f_time
        for k, b in enumerate(den.blocks):
            c = ca if k < boundary else cb
            if b.temporal:
                x = b(x, c, angle, None, src.cache["kv"][j], den.phys)[0]
                j += 1
            else:
                x = b(x, c, ang, None, None, den.phys)[0]
        o = den.head(x, ca if boundary > 8 else cb)
        ph = o[0].float().clamp(-clamp, clamp)
        ids.append(register(src.p, ph))
        p = p + (ph - p) / (1 - t) * d
        v = v + (o[2].float().clamp(-clamp, clamp) - v) / (1 - t) * d
    return torch.stack(ids, -1)


@torch.no_grad()
def run(seed):
    torch.set_num_threads(2)
    w = init(seed)
    tap = Tap(w)
    brain = load(w)
    by = {e.key: e for e in D.load_split(w.cfg)["dev"]}
    cases = json.load(open(OUT / "roots.json"))["roots"]
    z = dict(np.load(OUT / "facts.npz"))
    known = dict(np.load(OUT / f"actions_{seed}.npz"))
    delta = z["pos"][:, 1:5, 0] - z["initial"][:, None]
    moves = delta.any(-1)
    results = []
    t0 = time.monotonic()
    for left in range(0, len(cases), 12):
        part = PARTS / f"switch_{seed}_{left:03d}.npz"
        if part.exists():
            results.append(dict(np.load(part)))
            continue
        sub = cases[left : left + 12]
        n = len(sub)
        c = live.gather(
            w, [by[r["ep"]] for r in sub], [r["t"] - 39 for r in sub], 44, old.seedof("fork", left, "fix")
        )
        fn = observe(w, c, old.seedof("fork", left, "context"))
        cmd = torch.as_tensor(z["actions"][left : left + n, :, 0].astype(int), device="cuda")
        mix = moves[left : left + n]
        i = mix.argmax(1)
        j = (~mix).argmax(1)
        alt = (mix & (np.arange(4)[None] != i[:, None])).argmax(1)
        fix = c["fixation"][:, 40:41]
        key = old.seedof("branch", left, 0, 0)
        u = np.arange(left, left + n)
        ac = np.stack([i, j, alt], 1) + 1
        branches = [fn(torch.as_tensor(k[:, None], device="cuda")) for k in ac.T]
        trace = []
        for ai, bi in [(0, 1), (1, 0), (0, 2)]:
            src, dst = branches[ai], branches[bi]
            a, b = (torch.as_tensor(ac[:, k, None], device="cuda") for k in (ai, bi))
            with T.autocast(w.device, w.cfg):
                layers = torch.stack(
                    [
                        physical(w, src, dst, a, b, fix, key, nblock).cpu()
                        for nblock in (-1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9)
                    ],
                    1,
                ).numpy()
                passes = torch.stack(
                    [physical(w, src, dst, a, b, fix, key, passes=p).cpu() for p in (1, 2, 3)], 1
                ).numpy()
            np.testing.assert_array_equal(layers[:, -1], known["blind_phase"][u, ac[:, ai]])
            np.testing.assert_array_equal(layers[:, 0], known["blind_phase"][u, ac[:, bi]])
            trace.append(np.concatenate([layers, passes], 1))
        candidates = []
        for j0 in range(6):
            st = fn(cmd[:, j0 : j0 + 1])
            c["prev_action"][:, 40] = cmd[:, j0]
            c["action"][:, 40] = torch.as_tensor(z["actions"][left : left + n, j0, 1], device=w.device)
            initial = st.xy.clone()
            p0 = st.p[:, 0].float()
            cls = w.reader(p0, st.v[:, 0].float())
            out = later(w, tap, brain, st, c, 40, torch.zeros_like(initial), key)
            tok, lab, conf = live.measured(p0, out[0], cls, out[1])
            candidates.append(dict(step=(st.xy - initial)[:, 0].cpu().numpy(), tok=tok, cls=lab, conf=conf))
        data = {k: np.stack([q[k] for q in candidates], 1) for k in candidates[0]}
        data.update(
            flow=np.stack(trace, 1),
            commands=ac,
            valid=np.stack([mix.any(1) & (~mix).any(1)] * 2 + [mix.sum(1) > 1], 1),
        )
        save(part, **data)
        results.append(data)
        print(seed, left + n, round(time.monotonic() - t0, 1), flush=True)
    save(OUT / f"switch_{seed}.npz", **combine(results))


if __name__ == "__main__":
    run(int(sys.argv[1]))
