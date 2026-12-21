"""Independently re-sum the paired reports. No training, weight files or maps in Git."""

from pathlib import Path
import json, numpy as np, hashlib

R = Path(__file__).resolve().parent
P = R.parent


def digest(f):
    with open(f, "rb") as s:
        return hashlib.file_digest(s, "sha256").hexdigest()


def get(k):
    return json.loads((R / (k + ".json")).read_text())


def verify():
    done = {}
    for name in [
        "supply",
        "binding",
        "binding_output",
        "benefit",
        "scan",
        "other_worlds",
        "inside",
        "other_inside",
        "output",
        "other_output",
    ]:
        f = get(name)
        r = np.load(R / (name + ".npz"))
        count = 0
        for arm, val in f.items():
            for group, data in val.items():
                pair = r[arm + "__" + group]
                assert pair.shape == (96, 2) and np.isfinite(pair).all()
                total, n = pair.sum(0, dtype=np.float64)
                if "cases" in data:
                    assert n == data["cases"]
                np.testing.assert_allclose(total / n, data["mean"], rtol=1.0e-6, atol=1.0e-7)
                np.testing.assert_allclose(np.mean(data["seeds"]), data["mean"], rtol=1.0e-6, atol=1.0e-7)
                count += 1
        done[name] = count
    for name in ["same_tape", "retest", "frozen"]:
        d = get(name)
        r = np.load(R / (name + ".npz"))
        total = 0
        for arm, sub in d["values"].items():
            for k, v in sub.items():
                a, n = r[arm + "__" + k].sum(0)
                assert abs(a / n - v["estimate"][0]) < 1.0e-9 and n == v["n"]
                total += 1
        for arm, sub in d["comparisons"].items():
            a, b = arm.split("_minus_")
            for k, v in sub.items():
                assert (
                    abs(d["values"][a][k]["estimate"][0] - d["values"][b][k]["estimate"][0] - v[0]) < 1.0e-9
                )
        done[name] = total
    rec = np.load(R / "recovery.npz")
    for metric, t in get("recovery").items():
        for k in ["real", "corrupt", "belief", "place", "record", "temporal", "no_place"]:
            a, n = rec[metric + "__" + k].sum(0)
            assert abs(a / n - t[k]) < 1.0e-8
    sa = np.load(R / "safety_samples.npz")
    assert len(set(sa["worlds"])) == 96
    for metric, vals in get("safety").items():
        for i, k in enumerate(("native", "all", "none")):
            assert abs(vals[k] - sa[metric][:, :, i].mean()) < 1.0e-7
    orders = [get(x) for x in ["live_direct", "live_endpoint"]]
    for x in orders:
        assert x["step"] == 256 and len(x["steps"]) == 256
    for j, k in zip(*[x["steps"] for x in orders]):
        assert j["n"] == k["n"] and j["nexpert"] == k["nexpert"]
    controls = {}
    for s in (64, 256):
        q = get(f"cost_{s}")
        assert (
            q[0]["checks"]["targets_equal"]
            and q[0]["checks"]["earlier_equal"]
            and q[0]["checks"]["stored_equal"]
        )
        for mode in ("mix1", "mix2", "clean1"):
            assert all(v[mode]["gradient"] > 0.0 for v in q)
        controls[str(s)] = dict(
            median=float(np.median([v["reference"] for v in q[2:]])),
            median_added=float(np.median([v["mix1"]["seconds"] / v["reference"] for v in q[2:]])),
        )
    by_world = {}
    index = [
        ("inside", "all-none_joint"),
        ("output", "all-none_joint"),
        ("scan", "all-none"),
        ("scan", "truncated-none"),
    ]
    for name, k in index:
        p = np.load(R / f"{name}.npz")[k + "__all"]
        x = p[:, 0] / p[:, 1]
        by_world[name + "_" + k] = dict(
            positive=int((x > 0).sum()),
            min=float(x.min()),
            median=float(np.median(x)),
            worst_worlds=(np.argsort(x)[:5] + 888).tolist(),
        )
    world = R.parents[1] / "saccade_ap1/p1_world1/ckpt_10.pt"
    refs = {"world": digest(world)}
    for k in ("control", "oracle"):
        refs[k] = digest(P / f"20261220_law_demand/run/{k}_1800.pt")
    srcs = [R / "INSIDE.md", R / "PRIOR.md", R / "STRESS.md", R / "PLAN.md", R / "OUTPUT.md", R / "SWORD.md"]
    data = dict(
        verified=done,
        cost=controls,
        world_diagnostics=by_world,
        checkpoint_sha256=refs,
        locks={f.name: digest(f) for f in srcs},
    )
    (R / "verified.json").write_text(json.dumps(data, indent=1) + "\n")
    print(done, controls, by_world)


if __name__ == "__main__":
    verify()
