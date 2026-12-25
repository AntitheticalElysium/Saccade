"""Read-only summaries on whole worlds. Diagnostic head training varies the questions, never the policy goals."""

from pathlib import Path
import numpy as np, json, sys

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "run"
sys.path.insert(0, str(ROOT.parent / "20261219_phase4"))
from grade import estimates


def save(name, v):
    (ROOT / f"{name}.json").write_text(json.dumps(v, indent=1, allow_nan=False) + "\n")


def accuracy(y, z):
    return 0.5 * ((z[y > 0] > 0).mean() + (z[y == 0] <= 0).mean())


def trials():
    out = {}
    for k in ["eye", "mamba"]:
        for mode in ["base", "variable", "cross", "exposure", "variable2", "ablate"]:
            path = ROOT / f"{k}_{mode}.json"
            if not path.exists():
                continue
            for name, r in json.loads(path.read_text()).items():
                out[name] = {}
                z = dict(np.load(RUN / f"{name}.npz"))
                y = z["label"]
                for i in np.unique(z["cue"]):
                    mask = z["cue"] == i
                    d = {key: accuracy(y[mask], z[key][mask]) for key in ["on", "wrong", "deny"]}
                    d["mass"] = z["mass"][mask].mean(0).tolist()
                    d["best"] = float(z["mass"][mask].max(1).mean())
                    d["blank"] = z["blank"][mask].mean(0).tolist()
                    out[name][[6, 21, 37][i]] = d
                if r["age"] == 0:
                    # Variable requests on identical histories, restricting to conflicting answers.
                    u = np.load(ROOT.parent / "20261217_active_recollection/run/sites_dev.npz")["rows"]
                    a = np.load(ROOT.parent / "20261219_phase4/run/metadata_dev.npz")
                    js = np.flatnonzero(u[:, 1] >= 37)
                    labels = a["fix"][a["latest"][js, None] - np.array([6, 21, 37]), 1]
                    row, c = np.nonzero(labels != 4)
                    assert np.array_equal(c, z["cue"]) and np.array_equal(y, labels[row, c] > 4)
                    good = (labels < 4).any(1) & (labels > 4).any(1)
                    block = {}
                    for key in ["on", "wrong", "deny"]:
                        ok = np.ones(len(js), bool)
                        np.logical_and.at(ok, row, (z[key] > 0) == y)
                        block[key] = float(ok[good].mean())
                    block["n"] = int(good.sum())
                    out[name]["all_correct"] = block
            for a in dict.fromkeys((r["age"], r["arm"]) for r in json.loads(path.read_text()).values()):
                names = [f"{k}_{a[0]}_{a[1]}_{seed}" for seed in [9123, 9124, 9125]]
                if not all(w in out for w in names):
                    continue
                for i in out[names[0]]:
                    q = [out[j][i] for j in names]
                    print(
                        k,
                        a,
                        i,
                        np.round([z["on"] for z in q], 3),
                        "wrong",
                        np.round([z["wrong"] for z in q], 3),
                        "mass",
                        np.round([z.get("best", 0) for z in q], 2),
                    )
    save("capability", out)


def spatial():
    z = np.load(ROOT / "spatial.npz")
    scores = z["sc"].astype(float)
    assert abs(scores[:, :, 0] - scores[:, :, -1]).max() < 0.0001
    q = scores.mean(1)
    a = z["arms"]
    tab = {}
    for key, mask in [
        ("change", z["key"] == "change"),
        ("stable", z["key"] == "stable"),
        ("occluded", z["key"] == "occluded"),
        ("revision", (z["key"] == "change") & (z["meta"][:, 6] < 0.25 * z["meta"][:, 2])),
    ]:
        if mask.sum() < 2:
            continue
        data = {}
        for j, name in enumerate(a[:-1]):
            for u, k in enumerate(["mse", "hit", "lp"]):
                data[name + "_" + k] = q[mask, j, u]
                data[name + "_" + k + "_delta"] = q[mask, j, u] - q[mask, 0, u]
        meta = z["meta"][mask]
        data["admissible"] = meta[:, 2]
        data["fraction"] = meta[:, 6] / meta[:, 2]
        d = estimates(z["w"][mask], data)
        d["median_candidates"] = float(np.median(meta[:, 2]))
        d["weight_by_stat"] = z["trace"][mask].mean((0, 1, 2)).tolist()
        tab[key] = d
        print(
            key,
            mask.sum(),
            d["median_candidates"],
            np.round([d[str(i) + "_hit"][0] for i in a[:-1]], 4),
            np.round([d[str(i) + "_mse"][0] for i in a[:-1]], 6),
        )
    save("denoiser", tab)


def pressure():
    z = dict(np.load(ROOT / "pressure.npz"))
    out = {}
    for key, mask in [
        ("all", z["w"] > 0),
        ("conflict", z["conflict"]),
        ("drink", z["conflict"] & (z["tag"] == "drink")),
        ("cow", z["conflict"] & (z["tag"] == "cow")),
        ("plant", z["conflict"] & (z["tag"] == "plant")),
    ]:
        if sum(mask) < 1:
            continue
        w = z["w"][mask]
        sub = {k: z[k][mask] for k in z}
        data = {
            "cosine": sub["sim"],
            "repeat_cosine": sub["drawsim"],
            "base": sub["ng"] / sub["n"],
            "mass": sub["mass"].mean(1),
            "relative_norm": sub["norm"][:, 1] / np.maximum(1e-30, sub["norm"][:, 0]),
            "rms": sub["err"],
        }
        for j, k in enumerate(["whole", "focal", "rest", "outcome", "first", "second"]):
            ideal = sub["raw_gain"][:, j]
            data[k + "_prefer"] = (ideal.mean(-1) > 0).astype(float)
            data[k + "_prefer_mean"] = ideal.mean(-1)
            data[k + "_percentile"] = sub["percentile"][:, j].mean(-1)
            data[k + "_direction"] = (sub["correct_direction"][:, j].sum(-1) > 0).astype(float)
            for b, ind in [("soft", slice(0, 2)), ("recent", slice(2, 4)), ("all", slice(0, 4))]:
                data[k + "_" + b + "_share"] = sub["good_gradient"][:, j, ind].sum(1) / sub["total_gradient"][
                    :, j, ind
                ].sum(1).clip(min=1e-300)
        r = estimates(w, data)
        r["median_rel_norm"] = float(np.median(data["relative_norm"]))
        r["median_share"] = float(np.median(data["whole_all_share"]))
        r["median_mass"] = float(np.median(sub["mass"].max(1)))
        r["head_mass"] = sub["mass"].mean(0).tolist()
        r["max_rms"] = float(sub["err"].max())
        out[key] = r
        print(key, r["rows"], r["whole_prefer"], r["focal_prefer"], r["whole_all_share"], r["median_share"])
    save("pressure", out)


if __name__ == "__main__":
    for task in sys.argv[1:]:
        globals()[task]()
