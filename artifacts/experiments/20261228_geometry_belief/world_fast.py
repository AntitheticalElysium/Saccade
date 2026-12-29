"""CPU implementation of the same fixed one-step questions. Reuse the identical preceding frames."""

import torch
import numpy as np
import time, sys, json
from unittest.mock import patch
import world as W
from world import J, M, TR, HERE, HOME

REFERENCE = J.draw


def shared(model, cfg, w, st, t, none=False):
    assert not none
    den, cfg0, c, k = model.denoiser, cfg["shortcut"], w["c"], model.denoiser.k_max
    sl = slice(max(0, t - J.P), t + 1)
    n = sl.stop - sl.start
    gen = torch.Generator("cpu").manual_seed(t)
    signals = torch.full((1, n), cfg0["context_signal"])
    signals = signals.expand(k, -1).clone()
    signals[:, -1] = torch.arange(k)
    noise = [torch.randn(a[0, sl].shape, generator=gen) for a in w["P"].parts()]
    x = tuple(
        ((1 - M._bcast(signals / k, q)) * r + M._bcast(signals / k, q) * q[:, sl]).to(q.dtype)
        for q, r in zip(w["P"].parts(), noise)
    )
    code = M.shortcut_code(signals, k.bit_length() - 1, k)
    cache = den.new_cache()
    base = model.belief.memory(w["before"][:, sl])

    def run(j, cache, nrows):
        p = sl.start + j
        b = slice(j, j + 1)
        expand = lambda x: x.expand(nrows, *x.shape[1:])
        this = lambda key: expand(c[key][:, p : p + 1])
        row = torch.full((nrows, 1), p + J.P, dtype=torch.long)
        pos = this("position")
        layer = M.PlaceRun(
            den.place, st, torch.zeros_like(row), row, pos, this("world"), this("episode"), st.t
        )
        mem = (expand(base[:, b]), expand(w["record"][:, p : p + 1]))
        if nrows > 1:
            cache = dict(t=cache["t"], kv=[tuple(expand(y) for y in z) for z in cache["kv"]])
        return den.step(
            tuple(q[:nrows, b] for q in x),
            code[:nrows, b],
            this("prev_action"),
            mem,
            this("fixation"),
            cache,
            pos,
            place=layer,
        )

    for j in range(n - 1):
        _, kv = run(j, cache, 1)
        cache = den.commit(cache, kv)
    pred, _ = run(n - 1, cache, k)
    return pred[0][:, -1].float()[None]


def check():
    model, cfg, meta = W.network(2)
    reader = W.rgb()
    case = W.collect(model, 10, 0, "poor", 185)
    verdict = []

    def both(*a, **kwargs):
        tic = time.monotonic()
        fast = shared(*a, **kwargs)
        dt = time.monotonic() - tic
        tic = time.monotonic()
        original = REFERENCE(*a, **kwargs)
        gap = abs(original - fast).max().item()
        verdict.append(
            dict(
                original=time.monotonic() - tic,
                shared=dt,
                max=gap,
                relative=float((original - fast).norm() / original.norm()),
            )
        )
        print("comparison", verdict[-1], flush=True)
        assert gap < 0.0001
        return fast

    with patch.object(J, "draw", both):
        W.evaluate(model, cfg, reader, case, "time", [64, 153, 181], True)
    (HOME / "world_speed.json").write_text(json.dumps(verdict, indent=1) + "\n")


if __name__ == "__main__":
    check()
