"""Recompute the previous 48-number linked estimator on the active study's exact same motions.
Weights and calibration are frozen. This prepares inputs only. A TEST answer never teaches either fit.
"""

from pathlib import Path
import sys, time, json
import torch, numpy as np
from unittest.mock import patch
from base29 import G, HERE, RUN, GPU, sha, save

assert not GPU
sys.path.insert(0, str(G))
import relative as Q
import evaluate29 as U
from core29 import load

K = Q.K
W = Q.W
A = Q.A
N = W.N
assert Path(Q.__file__).parent == G
ROOT = RUN / "prior"
ROOT.mkdir(exist_ok=True)


def provenance():
    old = json.loads((G / "confirmation_check.json").read_text())["signature"]
    s = old["source"]
    vals = dict(
        net=sha(K.path("persistent-linked", W.TAPE)),
        scale=sha(A.U.file(True, "joint", "interval", W.TAPE)),
        observation=sha(W.W.E.files("correct", W.TAPE)),
        cal=sha(K.HERE / "calibrated-persistent-linked-120.json"),
    )
    assert vals["net"] == old["net"] and vals["scale"] == s["density"] and vals["observation"] == s["compare"]
    assert vals["cal"] == sha(G / "linked_calibration.json")
    return dict(**vals, program=sha(__file__), sensor=sha(HERE / "observation29.py"))


def calculate(net, cal, fit, raw, g, j, d, c, times):
    # One independent pose and measurement tape per episode.
    p = K.CE.params(net, d, "correct", 0, W.W.TIMES[::8])
    h = K.online(net, p, (torch.empty(0), None))
    t, rows = np.meshgrid(times, np.arange(1001), indexing="ij")
    a = K.read(net, cal, p, h, rows.flatten() * 0, rows.flatten(), t.flatten()).reshape(len(times), 1001, 2)
    with patch.object(W.W.E, "sensor", return_value=raw):
        risk = A.prefix(fit, g, j, (d, c))
    return a, risk


@torch.no_grad()
def run(mode, gs):
    sig = provenance()
    net, _ = K.restore("persistent-linked", W.TAPE)
    cal = K.temperature("persistent-linked", W.TAPE)
    fit = A.model()
    true_len = W.W.reach()
    tic = time.monotonic()
    for g in gs:
        assert g in (2, 3, 4, 5, 10, 20)
        fixed = W.W.E.sensor(g)
        group = load(g, mode, 28439)
        for j in range(1 if g == 10 else 12 if g == 20 else 24):
            if g == 10:
                # Reproduce actual earlier inputs, including the old draw convention.
                times = np.array([65, 134, 196, 430, 863])
                d, c = Q.T.sensors(g, j, mode, 1001)
                expected = Q.Geometry((d, c), fit, g, j)
            else:
                times = U.label(g, j, "dev" if g < 10 else "stop")[0]
                pose = group["pose"][j : j + 1].numpy()
                picked = W.W.choose(pose, true_len)
                raw = {k: v[j : j + 1] for k, v in fixed.items()}
                msg, feat = W.W.all_features(raw, g, pose, picked, "correct")
                d = dict(pose=pose, s=picked, correct=msg, correct_fields=feat.numpy().astype("float16"))
                c = N.record(g, j)
            ans, scale = calculate(net, cal, fit, fixed, g, j, d, c, times)
            if g == 10:
                gap = max(
                    float((ans[i, :t] - expected.deltas(t)["linked"]).abs().max())
                    for i, t in enumerate(times)
                )
                assert gap < 1e-5 and torch.equal(scale, expected.body)
                save("prior_check", dict(gap=gap, source=sig, steps=times.tolist()))
                print("prior receipt", gap)
            else:
                path = ROOT / f"{g}-{j}-{mode}.npz"
                with path.with_suffix(".temp").open("wb") as f:
                    np.savez(
                        f,
                        d=ans.numpy(),
                        path=scale.numpy(),
                        times=times,
                        source=json.dumps(sig, sort_keys=True),
                        pose=d["pose"][0],
                    )
                path.with_suffix(".temp").replace(path)
        print("earlier", mode, g, time.monotonic() - tic, flush=True)
        N.D.shard.cache_clear()


if __name__ == "__main__":
    for mode in sys.argv[1].split(","):
        run(mode, list(map(int, sys.argv[2:])))
