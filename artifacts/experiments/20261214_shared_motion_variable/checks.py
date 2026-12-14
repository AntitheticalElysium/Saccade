"""Verify future independence, caching, pass count and ability to turn the adapter fully off. Time full steps."""

import sys
from unittest.mock import patch
import torch, numpy as np
from .fit import contexts
from .core import World, OUT, live, dump
from saccade import data as D


def maxerr(a, b):
    return float((a.float() - b.float()).abs().max())


@torch.no_grad()
def verify(seed, arm, var):
    w = World(seed, arm, var)
    base = World(seed, arm)
    train = [e for e in D.load_split(w.cfg)["train"] if e.T >= 65][40:44]
    starts = [0] * 4
    j = 23
    original = live.gather

    def pixels(*args):
        x = original(*args)
        x["frames"][:, j:] = x["frames"][:, j:].flip(0)
        x["reward"][:, j:] += 1
        x["action"][:, j:] = x["action"][:, j:].flip(0)
        return x

    def changed(*args):
        x = pixels(*args)
        x["position"][:, j + 1 :] += 11
        return x

    observed = contexts(w, train, starts, 40, 274612)
    with patch.object(live, "gather", changed):
        perturbed = contexts(w, train, starts, 40, 274612)
    assert not torch.equal(observed["p"][:, j:], perturbed["p"][:, j:])
    diffs = {}
    for k, v in observed.items():
        stop = j + 1 if k in ("r0", "r1", "r2", "r3", "m", "pos", "rec", "a", "fix") else j
        diffs[k] = maxerr(v[:, :stop], perturbed[k][:, :stop])
    # Changing later positions changes the size of the batched donor matrix. Isolate this
    # FP32 reduction sensitivity from any leakage of image content or outcomes.
    with patch.object(live, "gather", pixels):
        content = contexts(w, train, starts, 40, 274612)
    for k, v in observed.items():
        stop = j + 1 if k in ("r0", "r1", "r2", "r3", "m", "pos", "rec", "a", "fix") else j
        assert torch.equal(v[:, :stop], content[k][:, :stop]), (k, maxerr(v[:, :stop], content[k][:, :stop]))
        if k in ("r0", "r1", "r2", "r3"):
            torch.testing.assert_close(v[:, :stop], perturbed[k][:, :stop], rtol=1e-5, atol=1e-5)
        else:
            assert diffs[k] == 0

    c = original(base, train, starts, 56, 20533)
    st0 = base.prefix(c, 40, 83401)
    st = w.prefix(c, 40, 83401)
    assert torch.equal(st0.bank.P, st.bank.P) and torch.equal(st0.bank.W, st.bank.W)
    assert all(torch.equal(x, y) for p, q in zip(st0.cache["kv"], st.cache["kv"]) for x, y in zip(p, q))
    step = c["position"][:, 40:41] - st.xy
    keep = w.adapter
    w.adapter = None
    a = base.generate(st0.fork(), c, 40, step, 5801)
    b = w.generate(st.fork(), c, 40, step, 5801)
    assert all(torch.equal(x, y) for x, y in zip((a[0], a[1], a[2], *a[3]), (b[0], b[1], b[2], *b[3])))
    w.adapter = keep
    passed = {k: 0 for k in ("base", "learned")}

    def observe(k):
        def hook(mod, x, y):
            passed[k] += 1

        return hook

    h1 = base.den.blocks[0].register_forward_hook(observe("base"))
    h2 = w.den.blocks[0].register_forward_hook(observe("learned"))
    a = base.generate(st0.fork(), c, 40, step, 5801)
    y = st.fork()
    b = w.generate(y, c, 40, step, 5801)
    h1.remove()
    h2.remove()
    assert passed["base"] == passed["learned"]
    assert torch.equal(y.xy, st.xy + step) and torch.equal(y.xy, y.bank.frame[0])
    with patch.object(live, "gather", changed):
        corrupted = live.gather(w, train, starts, 56, 20533)
    corrupted["action"] = c["action"]
    c2 = w.generate(st.fork(), corrupted, 40, step, 5801)
    assert torch.equal(b[0], c2[0]) and torch.equal(b[2], c2[2]) and torch.equal(b[3][0], c2[3][0])
    assert w.adapter.context is None

    # Timings include the sampler, eye, outcome, motion selection, bank, and context commit. No judge.
    def batch(world, s):
        for i in range(12):
            d = world.sampled_step(s, c["prev_action"][:, 40 + i : 41 + i], 90582 + i)
            world.generate(s, c, 40 + i, d, 642714 + i, diagnostics=False)
        return s

    import time

    raw = {"base": [], "learned": []}
    for key in ("base", "learned", "base", "learned", "learned", "base", "learned", "base"):
        model, branch = (base, st0) if key == "base" else (w, st)
        start = branch.fork()
        torch.cuda.synchronize()
        tic = time.perf_counter()
        batch(model, start)
        torch.cuda.synchronize()
        raw[key].append((time.perf_counter() - tic) * 1000 / 12)
    report = dict(
        cached_change=diffs,
        photo_outcome_change_exact=True,
        prefix_unchanged=True,
        forward_calls=passed,
        inactive_exact=True,
        target_free=True,
        same_location=True,
        ms_per_step_4=raw,
        mean_ms={k: float(np.mean(v[1:])) for k, v in raw.items()},
    )
    dump(OUT / f"check_{seed}_{arm}.json", report)
    print(seed, arm, report, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    for arm in ("native", "spatial"):
        verify(73034, arm, sys.argv[1])
