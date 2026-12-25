"""Consistency of reported measurements against paired outputs. No model updates."""

from pathlib import Path
import json, sys
import numpy as np

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "run"


def get(k):
    return json.loads((ROOT / (k + ".json")).read_text())


def action():
    rows = {}
    for who in ("eye", "mamba"):
        d = get("cue_" + who)
        for k, r in d.items():
            z = np.load(RUN / f"{k}.npz")
            p = z["trials"]
            assert np.array_equal(p[0, ::2], p[0, 1::2]) and np.all(p[1, ::2] != p[1, 1::2])
            if not rows:
                ref = p.copy()
            assert np.array_equal(ref, p)
            assert (p[4, ::2] + p[4, 1::2] == 1).all()
            assert np.array_equal(z["deny"][::2], z["deny"][1::2])
            assert r["deny"]["both"] == 0 and abs(r["deny"]["accuracy"] - 0.5) < 1.0e-6
            ok = (z["on"] > 0) == (p[4] > 0)
            assert abs(ok.mean() - r["on"]["accuracy"]) < 1.0e-6
            assert abs(ok.reshape(-1, 2).all(1).mean() - r["on"]["both"]) < 1.0e-6
            name = who + "_" + r["arm"]
            rows.setdefault(name, []).append(
                [
                    r["on"]["accuracy"],
                    r["on"]["both"],
                    r["on"]["unique"],
                    r["on"]["repeated"],
                    r["on"]["older"],
                    r["wrong"]["accuracy"],
                    r["on"]["peak"],
                ]
            )
    assert all(len(v) == 3 for v in rows.values())
    out = dict(
        order=["accuracy", "both", "once", "multiple", "older", "wrong", "peak"],
        rows=rows,
        prefixes=p.shape[1] // 2,
        observed_once=int((p[3] == 1).sum()),
        observed_many=int((p[3] > 1).sum()),
        older=int((p[2] < 16).sum()),
        games=int(len(np.unique(z["game"]))),
    )
    print({k: v for k, v in out.items() if k != "rows"})
    for k, v in rows.items():
        print(k, np.round(np.array(v)[:, 0], 3), np.round(np.array(v).mean(0), 3))
    (ROOT / "association.json").write_text(json.dumps(out, indent=1) + "\n")


def eye():
    d = get("natural")
    p = np.load(ROOT / "eye_scores.npz")
    if (RUN / "initial_natural.npz").exists():
        init = np.load(RUN / "initial_natural.npz")
        new = np.load(RUN / "natural.npz")
        err = max(abs(init[q] - new[q]).max() for q in init.files)
        print("Regrade max", err)
        assert err < 1.0e-5
    for k, v in d.items():
        for key, y in v["scores"].items():
            for base, a in y["seeds"].items():
                x = p[f"{k}_{key}_{base}"]
                np.testing.assert_allclose(x.mean(1), a, atol=1.0e-8)
                np.testing.assert_allclose(x.mean(), y[base][0], atol=1.0e-8)
                assert len(np.unique(p[f"{key}_games"])) == y["worlds"]
    print("natural", len(d), "fits per seed, plus no extra query")


def spatial():
    z = np.load(ROOT / "spatial.npz")
    x = np.load(ROOT / "exact_cross.npz")
    assert np.array_equal(z["w"], x["w"]) and np.array_equal(z["key"], x["groups"])
    assert x["legal"].min() == 1
    ref = z["sc"][:, :, [0, 8], :2]
    diff = abs(ref - x["y"][:, :, 0])
    print(
        "Crossover max differences in error and hits",
        diff.max((0, 1, 2)),
        "same classifications",
        float((diff[..., 1] == 0).mean()),
    )
    for name in ["change", "stable", "occluded"]:
        mask = z["key"] == name
        s = z["sc"][mask].mean(1)
        d = get("denoiser")[name]
        for j, arm in enumerate(z["arms"][:-1]):
            assert abs(d[arm + "_hit"][0] - s[:, j, 1].mean()) < 1.0e-6
        print(name, mask.sum(), get("exact_cross")[name]["hit_belief_gain"])


if __name__ == "__main__":
    for a in sys.argv[1:]:
        globals()[a]()
