"""Low-priority CPU forecast measurements, isolated code for each world.

The 26 December comparison already implemented the two causal retrieval
operators and their independent recurrence. Here the corrected shared
world's forecasts use the same route and its own learned observations.
"""

import sys, os, inspect, gc
from pathlib import Path
import numpy as np

D = Path(__file__).resolve().parent
R = D / "run"
REVIEW = D.parent / "20261226_memory_review"
ROOT = D.parents[2]


def setup(role, age):
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    olds = role == "old"
    folder = {"old": "saccade_ap15", "pilot": "saccade_asking_craftax", "new": "saccade_ap1_shared_craftax"}[role]
    package = {
        "old": ROOT,
        "pilot": D.parent / "20261225_grown_together" / "arm" / "craftax",
        "new": D / "arm" / "craftax",
    }[role]
    sys.path[:0] = [str(package), str(REVIEW)]
    # Resolve the package before the earlier CPU harness adds its own search paths.
    from saccade import model as M

    args = sys.argv
    try:
        sys.argv = [args[0], "old" if olds else "new", str(age)]
        import cpu_mamba as p
        import cross as X
    finally:
        sys.argv = args
    p.snap = ROOT / "artifacts" / folder / "p1_world1" / f"ckpt_{age:02d}.pt"
    assert p.snap.exists() and Path(p.M.__file__).resolve().parent == package / "saccade"
    expr = "(b + h)[:, :, None, :] - torch.diag_embed(h)"
    body = inspect.getsource(p.cpu)
    assert body.count(expr) == 1
    ns = dict(p.cpu.__globals__)
    exec(body.replace(expr, "b[:, :, None, :] + (h[:, :, None, :] - torch.diag_embed(h))"), ns)
    M.FunctionalMamba3.forward = ns["cpu"]
    return p, X


def score(role, age, n, offset=0, step=1):
    p, X = setup(role, age)
    w, cfg = p.load()
    w.eval().requires_grad_(False)
    z = dict(np.load(REVIEW / "craftax_metadata.npz"))
    dest = R / f"forecast_{role}_{age}"
    dest.mkdir(exist_ok=True)
    assert 0 < n <= 72
    cases = np.linspace(0, 71, n, dtype=int)[offset::step]
    torch = p.torch
    with torch.no_grad():
        for k, i in enumerate(cases):
            pair = [int(i), int(i) + 72]
            path = dest / f"{i:02d}.npz"
            if path.exists():
                continue
            graphs = {}
            for j in pair:
                ev = X.prep(w, cfg, j, check=True)
                c = ev["c"]
                ok = ~c["first"][0]
                np.testing.assert_allclose(c["reward"][0, ok].numpy(), z["reward"][j], atol=1.0e-6)
                np.testing.assert_array_equal(c["terminated"][0, ok].numpy(), z["death"][j])
                np.testing.assert_array_equal(np.where(ok.numpy())[0], z["clock"][j] + 1)
                graphs[j] = ev
            rows = []
            extra = []
            for j in pair:
                ev = graphs[j]
                cases_ = {
                    name: X.replay(w, ev, d, name)
                    for name, d in [
                        ("own", ev["theta"]),
                        ("other", graphs[(j + 72) % 144]["theta"]),
                        ("none", None),
                        ("life", ev["theta"]),
                    ]
                }
                err = np.abs(cases_["own"] - ev["base"])
                assert np.isfinite(err).all() and err.mean() < 1.0e-4, (j, err.mean(), err.max())
                rows.append(np.stack(list(cases_.values()), 0))
                extra.append([float(err.mean()), float(err.max())])
            with path.with_suffix(".part").open("wb") as h:
                np.savez_compressed(h, ids=pair, score=rows, checks=extra, names=list(cases_))
            path.with_suffix(".part").replace(path)
            p.note("pair", i, k + 1, "of", len(cases), "replay", np.max(extra, 0).round(7))
            del ev, graphs, rows
            gc.collect()
    assert not torch.cuda.is_initialized()


if __name__ == "__main__":
    score(sys.argv[1], *map(int, sys.argv[2:]))
