"""Check the reported figures against saved paired draws, no models required."""

from fresh import ROOT
import json, numpy as np


def read(p):
    return json.loads(p.read_text())


for d in (ROOT, ROOT / "canonical"):
    z = np.load(d / "paired.npz")
    s = z["sites"]
    assert np.array_equal(s, np.load(d / "sites.npz")["sites"])
    assert len(s) == 847 and len(np.unique(s["w"])) == 96 and (s["t"] > s["s"]).all()
    a = z["score"]
    assert a.shape == (847, 2, 12, 8) and np.isfinite(a).all()
    assert abs(a[:, :, 0] - a[:, :, 9]).max() < 0.00002
    for i, j in [("i", "b"), ("h", "j")]:
        x, y = s[i], s[j]
        assert (np.maximum(abs(x // 7 - y // 7), abs(x % 7 - y % 7))[x >= 0] >= 3).all()
    ok = s["a"] >= 0
    hh = s["h"]
    c = s["a"]
    assert (np.maximum(abs(hh // 7 + 1 - c // 9), abs(hh % 7 + 1 - c % 9))[ok] <= 1).all()
    stats = read(d / "delayed.json")
    tests = [
        ("delayed", ["32", "64", "128"], 0, "mse_gain"),
        ("all_returns", ["return", "cross"], 1, "local_gain"),
    ]
    for name, tags, k, key in tests:
        mask = np.isin(s["tag"], tags)
        v = a[mask].astype(float)
        assert abs((v[:, :, 1, k] - v[:, :, 0, k]).mean() - stats[name][key][0]) < 1.0e-10
    loop = np.load(d / "loop.npz")
    assert (loop["look"][:, :, 0] == loop["look"][:, :, 4]).all()
    assert np.allclose(loop["control"].sum(-1), 1, atol=0.00001)
    pr = np.load(d / "proxy.npz")
    assert pr["a"].shape == (480, 11, 4) and np.isfinite(pr["a"]).all()
    assert not np.count_nonzero(pr["a"][:, 0, 2])
    assert (
        read(d / "opportunities.json")["all"]["counts"]["cells"]
        == read(d / "visits.json")["all"]["n"]
        == 179638
    )
nat = np.load(ROOT / "canonical" / "transfer.npz")
assert np.array_equal(nat["sites"], s)
assert np.array_equal(nat["errors"][:, :, 0, 3:], nat["errors"][:, :, 1, 3:])
assert np.isfinite(nat["errors"]).all()
print(
    "Both protocols, input matching, repeats, scoring, free looks, cache probes and natural transfer checks passed."
)

draw = np.load(ROOT / "canonical/draw.npz")
assert np.array_equal(draw["sites"], s)
d = draw["errors"]
assert d.shape == (847, 2, 2, 7) and np.isfinite(d).all()
assert np.allclose(d[:, 0, :, 3:5], d[:, 1, :, 3:5])
stats = read(ROOT / "canonical/draw.json")
ordinary = np.isin(s["tag"], ["4", "8", "32", "64", "128"])
assert (
    abs(
        (d[ordinary, :, 0, 1].astype(float) - d[ordinary, :, 1, 1]).mean()
        - stats["ordinary"]["latent_reduction"][0]
    )
    < 1.0e-10
)
print("Full draw checks passed.")
