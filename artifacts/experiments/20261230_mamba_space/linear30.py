"""Blocked dual ridge on every SSM coefficient, the corresponding public state and structured control.
The reference history of the same walk is an analyst-only ceiling, never available to the normal readers."""

import json, time, sys
from pathlib import Path
import torch
import numpy as np
from base30 import D, RUN, HERE, OLD, check, sha, save, GPU
from score29 import boots, ci

MEASURE = ("clean", "good", "poor")
ORDER = (*range(10, 20), 20, 2, 3, 4, 5)
N = 12
SIZE = 6 * 4 * 64 * 64
PENALTY = np.power(10.0, np.arange(-4, 4))
UNITS = ("error", "position", "size")


def matrixfile(name):
    return RUN / ("private-" + name)


def open_data(name, k):
    # No private-state copy is loaded into the agent.
    root = matrixfile(name)
    initial = set()
    worst = np.zeros(2)
    low = {}
    for i, g in enumerate(ORDER):
        for m, mode in enumerate(MEASURE):
            with np.load(root / f"{g}-{mode}.npz") as f:
                raw = json.loads(str(f["source"]))
                assert (
                    raw["storage"] == sha(HERE / "private30.py")
                    and raw["name"] == name
                    and raw["g"] == g
                    and raw["mode"] == mode
                )
                assert tuple(raw["dates"]) == tuple(range(256, 961, 64))
                initial.add(raw["model"])
                worst = np.maximum(worst, f["peak"])
                for source in dict.fromkeys((k, "signed", "truth", "body")):
                    z = f[source].reshape(24, N, -1)
                    if source not in low:
                        low[source] = np.empty((360, 3, N, z.shape[-1]), dtype=z.dtype)
                    low[source][i * 24 : i * 24 + 24, m] = z
    assert len(initial) == 1
    a = low["signed"]
    b = low["truth"]
    assert np.allclose(low["body"] + a, b, atol=1.0e-6)
    magnitude = np.log(0.01 + np.linalg.norm(a.reshape(360, 3, N, 3, 2), axis=-1))
    y = np.concatenate([a, b, magnitude], -1)
    return low[k], y, low["body"], worst, initial.pop()


def kernel(x, contrast=False, dev="cuda", cols=3072):
    r, s, q, d = x.shape
    assert r == 360 and s == 3
    count = 240 * s * q
    y = torch.empty((r * s * q, count), device=dev, dtype=torch.float32).zero_()
    for first in range(0, d, cols):
        check()
        b = torch.as_tensor(np.ascontiguousarray(x[..., first : first + cols]), device=dev).float()
        if contrast:
            b = b - b[:, 0:1]
        b = b.flatten(0, 2)
        t = b[:count]
        features = (b - t.mean(0)) / t.std(0, unbiased=False).clamp_min(1.0e-6)
        y.addmm_(features, features[:count].T)
    mean = y[:count].diagonal().mean()
    assert float(mean) > 0 and torch.isfinite(y).all()
    return y / mean


def regression(k, y):
    dev = k.device
    x = torch.as_tensor(y.reshape(-1, y.shape[-1]), device=dev)
    train, seen = 240 * 3 * N, 264 * 3 * N
    base = x[:train].double()
    m = base.mean(0)
    sd = base.std(0, unbiased=False).clamp_min(1.0e-6)
    g = (x.double() - m) / sd
    assert train == k.shape[1]
    scores = []
    fits = []
    with torch.no_grad():
        target = g[:train]
        eye = k[:train].double()
        eye = (eye + eye.T) / 2
        val = k[train:].double()
        for lam in PENALTY:
            check()
            key = eye.clone()
            key.diagonal().add_(float(lam))
            # Exact solver on the training kernel, with explicit symmetrization.
            solution = torch.linalg.solve(key, target)
            check()
            z = val @ solution
            error = (z[: seen - train] - g[train:seen]).square().mean(0)
            trainerror = (lam * solution).square().mean(0)
            scores.append(
                [
                    [float(r[s:e].mean()) for r in [trainerror, error]]
                    for s, e in [(0, 6), (6, 12), (12, 15)]
                ]
            )
            fits.append((m + z[seen - train :] * sd).cpu().numpy().reshape(96, 3, N, 15))
            del key
    a = np.stack(scores)
    chosen = a[:, :, 1].argmin(0)
    pred = np.concatenate(
        [fits[j][..., s:e] for j, (s, e) in zip(chosen, ((0, 6), (6, 12), (12, 15)))], -1
    )
    return pred, dict(penalty=PENALTY[chosen], all=a)


def interval(x):
    assert x.shape == (96,)
    return [float(x.mean()), *ci(boots(len(x)) @ x / len(x))]


def evaluate(y, body, pred):
    assert y.shape == (360, 3, N, 15)
    target = y[264:].astype(float)
    mean = np.zeros_like(target) + y[:240].mean((0, 1, 2), dtype=float)
    mean[..., :6] = 0
    sensor = mean.copy()
    sensor[..., 12:] = y[:240, ..., 12:].mean((0, 2), dtype=float)[:, None, :]
    baseline = mean.copy()
    baseline[..., 6:12] = body[264:]
    pool = {**pred, "reference": mean, "instrument": sensor, "reported": baseline}
    full = {}
    for rep, fit in pool.items():
        err = fit - target
        d = np.linalg.norm(err[..., :12].reshape(96, 3, N, 6, 2), axis=-1)
        sc = err[..., 12:] ** 2
        full[rep] = np.concatenate([d, sc], -1).mean(2)
    summary = {}
    for key, v in full.items():
        out = summary[key] = {}
        for i, m in enumerate(MEASURE):
            out[m] = dict(
                average=v[:, i].mean(0),
                vs_reference=[interval(w) for w in (v[:, i] - full["reference"][:, i]).T],
            )
            if key in pred:
                swap = pred[key][np.arange(len(v)) ^ 2]
                paired = np.linalg.norm(swap[:, i, :, 4:6] - target[:, i, :, 4:6], axis=-1).mean(1)
                out[m].update(
                    vs_swapped=interval(v[:, i, 2] - paired),
                    vs_current=interval(v[:, i, 2] - full["current"][:, i, 2]),
                )
    return summary


def test():
    # Compare the blocked implementation against scalar products and a known linear target.
    g = np.random.default_rng(12)
    x = g.standard_normal((360, 3, N, 22)).astype("float32")
    x += g.standard_normal((360, 1, N, 22)).astype("float32")
    truth = g.standard_normal((22, 3))
    y = x.reshape(-1, 22) @ truth
    n = 240 * 3 * N
    dev = "cuda" if GPU else "cpu"
    tests = {}
    for contrast in (False, True):
        z = x - x[:, 0:1] if contrast else x
        inp = z.reshape(-1, 22).astype(float)
        inp = (inp - inp[:n].mean(0)) / inp[:n].std(0)
        k = kernel(x, contrast, dev, cols=11)
        ix = g.integers(len(inp), size=400)
        j = g.integers(n, size=400)
        err = np.max(abs((inp[ix] * inp[j]).mean(1) - k[ix, j].cpu().numpy()))
        assert err < 1.0e-5
        tests[str(contrast)] = float(err)
        del k
    k = kernel(x, False, dev, cols=11)
    v = np.ascontiguousarray(np.tile(y, (1, 5)).reshape(360, 3, N, 15).astype("float32"))
    p, table = regression(k, v)
    gap = float(np.mean((p - v[264:]) ** 2) ** 0.5)
    assert gap < 0.003
    print(tests, gap, flush=True)
    save("ridge_check", dict(gram=tests, solver_rms=gap, source=sha(__file__)))


def run(name):
    assert GPU
    torch.backends.cuda.matmul.allow_tf32 = False
    assert json.loads((HERE / "ridge_check.json").read_text())["source"] == sha(__file__)
    tic = time.monotonic()
    data = {}
    predictions = {}
    labels = None
    for kind in ["h", "current", "carry"] + (["active"] if name == "joint" else []):
        blob, y, b, worst, identifier = open_data(name, kind)
        if labels is not None:
            assert np.array_equal(labels, y)
        labels = y
        for cond in [False, True] if kind in ("carry", "h") else [False]:
            feature = kind + ("_difference" if cond else "")
            k = kernel(blob, cond)
            p, detail = regression(k, y)
            data[feature] = detail
            predictions[feature] = p
            print(name, feature, p.shape, detail["penalty"], round(time.monotonic() - tic, 2), flush=True)
            del k
        del blob
    score = evaluate(y, b, predictions)
    dst = RUN / f"ridge_{name}.npz"
    np.savez_compressed(dst, **predictions, target=y[264:], body=b[264:])
    save(
        f"ridge_{name}",
        dict(
            arms=data,
            score=score,
            axes=list(UNITS),
            lags=[16, 64, 256],
            worst=worst,
            model=identifier,
            source=sha(__file__),
            data=sha(dst),
        ),
    )
    for who in score:
        print(who, [round(score[who][m]["average"][2], 4) for m in MEASURE], flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "test":
        test()
    else:
        run(sys.argv[1])
