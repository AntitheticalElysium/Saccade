"""Whole walks, after matching checks. First 24 and prespecified 72 have distinct summaries."""

import json, sys
import numpy as np
from world_metrics import ARM, estimate
from forecast_score import HOME, ROOT, FEATURES

CONDITIONS = ["poor-guarded", "poor-bare", "clean-guarded"]
ORIGINAL = CONDITIONS + ["poor-off", "clean-off", "clean-bare"]
LABEL = ORIGINAL + ["allow-" + a for a in CONDITIONS]
PAIRS = {
    "vs_declining": (6, 3),
    "vs_guarded": (6, 0),
    "vs_weighted_filed": (6, 7),
    "file_vs_declining": (7, 3),
    "file_effect": (7, 1),
    "health": (8, 5),
    "health_vs_guarded": (8, 2),
    "remaining": (6, 5),
    "decline_if_clean": (4, 5),
}


def table(deck):
    signed = set()
    output = []
    for g, j in deck:
        records = []
        for tag in ORIGINAL:
            camera = tag.split("-")[0]
            location = ROOT / (
                f"off-{g}-{j}-{camera}.npz" if tag.endswith("-off") else f"frame-{g}-{j}-{tag}.npz"
            )
            with np.load(location) as a:
                records.append(dict(a))
        gap = []
        for i, k in enumerate(CONDITIONS):
            with np.load(ROOT / f"accept-{g}-{j}-{k}.npz") as a:
                x = dict(a)
            assert int(x["g"]) == g and int(x["j"]) == j and str(x["arm"]) == k
            signed.add(str(x["source"]))
            old = records[i]
            for key in ("prior", "react"):
                delta = abs(old[key] - x[key]).max()
                assert delta < 0.00001
                gap.append(float(delta))
            signature = json.loads(str(x["source"]))
            for key, value in json.loads(str(old["source"])).items():
                if key in signature and key != "kernel":
                    assert signature[key] == value
            records.append(x)
        for entry in records:
            assert np.array_equal(entry["t"], records[0]["t"]) and np.array_equal(
                entry["kind"], records[0]["kind"]
            )
            assert np.array_equal(entry["scores"][..., 4], records[0]["scores"][..., 4])
        output.append(
            dict(
                scores=np.stack([x["scores"] for x in records]),
                weights=np.stack([x["weights"] for x in records[-3:]]),
                kind=records[0]["kind"],
                side=(g + j) % 2,
                gap=max(gap),
            )
        )
    assert len(signed) == 1
    return {k: np.stack([r[k] for r in output]) for k in output[0]}


def summary(d, idx):
    a = d["scores"][idx].astype(float)
    kind = d["kind"][idx]
    b = d["weights"][idx].sum(0)
    out = {
        "n": len(a),
        "mean_weight": (b[..., 1] / b[..., 0]).tolist(),
        "max_reward_change": float(d["gap"][idx].max()),
    }
    bag = np.random.default_rng(1684).integers(len(a), size=(5000, len(a)))
    for key, eligible in [("return", kind == 4), ("recent", kind == 2), ("all", kind >= 0)]:
        count = eligible.sum((1, 2))
        y = (a * eligible[:, None, :, :, None]).sum((2, 3))
        result = out[key] = dict(cells=int(count.sum()))
        for n, metric in enumerate(FEATURES[:4]):
            v = y[:, :, n]
            t = result[metric] = dict(mean={p: estimate(v[:, i], count, bag) for i, p in enumerate(LABEL)})
            for name, (i, k) in PAIRS.items():
                t[name] = estimate(v[:, i] - v[:, k], v[:, k], bag)
    return out


def read(mode):
    initial = [0, 3, 7, 12, 16, 21]
    roster = initial if mode == "first" else [s for s in range(24) if s not in initial]
    d = table([(k, s) for s in roster for k in (2, 3, 4, 5)])
    result = {
        k: summary(d, v)
        for k, v in (("all", d["side"] >= 0), ("small", d["side"] == 0), ("large", d["side"] == 1))
    }
    g = result["all"]["return"]["code"]
    result["next"] = bool(g["vs_declining"][0] < 0 and g["health"][0] <= 0.05)
    for key in ("return", "recent", "all"):
        print(key)
        for score in FEATURES[:4]:
            q = result["all"][key][score]
            print(score, " ".join(str(k) + " %.2f" % (q[k][0] * 100) for k in PAIRS))
    print("extend?", result["next"])
    (HOME / f"admission_{mode}.json").write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    assert sys.argv[1] in ("first", "other")
    read(sys.argv[1])
