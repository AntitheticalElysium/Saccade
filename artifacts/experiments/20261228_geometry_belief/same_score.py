"""Matched loss changes with all historical rows identical."""

from pathlib import Path
import json, numpy as np, hashlib
from world_metrics import estimate
from forecast_score import FEATURES, HOME, ROOT

NAMES = ("file", "off", "move", "trust", "both", "equal", "pair", "full", "full_ungated")
COMPARISONS = dict(
    read_only=(4, 1),
    trust_only=(3, 1),
    read_vs_wrong=(4, 0),
    reliable_change=(4, 3),
    position_only=(2, 1),
    weight_at_shift=(4, 2),
    mean_vs_off=(5, 1),
    pair_vs_off=(6, 1),
    versus_mean=(4, 5),
    versus_pair=(4, 6),
    all_history=(7, 4),
    new_history_without_weight=(8, 2),
)


def load():
    values = []
    sources = set()
    stamps = set()
    for j in [0, 3, 7, 12, 16, 21]:
        for g in range(2, 6):
            with np.load(ROOT / "episode" / f"{g}-{j}.npz") as f:
                q = dict(f)
            assert tuple(q["arm"]) == NAMES[:7]
            assert int(q["j"]) == j and int(q["g"]) == g
            sources.add(str(q["source"]))
            stamps.add(str(q["fingerprint"]))
            scores = [*q["scores"]]
            for tag in ["accept", "frame"]:
                with np.load(ROOT / f"{tag}-{g}-{j}-poor-guarded.npz") as x:
                    assert np.array_equal(q["t"], x["t"])
                    assert np.array_equal(q["kind"], x["kind"])
                    if tag == "accept":
                        assert str(q["source"]).startswith(str(x["source"]) + ":")
                    scores.append(x["scores"])
            assert all(np.array_equal(s[..., 4], scores[0][..., 4]) for s in scores)
            values.append(
                dict(
                    scores=np.stack(scores).astype("float64"), kind=q["kind"], gap=q["gap"], size=(g + j) % 2
                )
            )
    assert len(sources) == 1 and len(stamps) == 24
    assert next(iter(sources)).endswith(hashlib.sha256((HOME / "same_records.py").read_bytes()).hexdigest())
    return {k: np.stack([v[k] for v in values]) for k in values[0]}


def group(a, sel):
    values, kind = a["scores"][sel], a["kind"][sel]
    n = len(kind)
    bag = np.random.default_rng(6113).integers(n, size=(5000, n))
    out = dict(walks=n, check=a["gap"][sel].max(0).tolist())
    for panel, mask in [("return", kind == 4), ("recent", kind == 2), ("all", kind >= 0)]:
        count = mask.sum((1, 2))
        d = (values * mask[:, None, :, :, None]).sum((2, 3))
        sub = out[panel] = dict(n=int(count.sum()))
        for i, k in enumerate(FEATURES[:4]):
            v = d[:, :, i]
            block = sub[k] = dict(mean={tag: estimate(v[:, z], count, bag) for z, tag in enumerate(NAMES)})
            for tag, (u, w) in COMPARISONS.items():
                block[tag] = estimate(v[:, u] - v[:, w], v[:, w], bag)
    return out


if __name__ == "__main__":
    a = load()
    report = {
        k: group(a, x)
        for k, x in [("all", a["size"] >= 0), ("large", a["size"] == 1), ("small", a["size"] == 0)]
    }
    (HOME / "same_results.json").write_text(json.dumps(report, indent=1, allow_nan=False) + "\n")
    for test in ("return", "all"):
        for key in ("code", "rgb_zero"):
            print(test, key)
            for k in COMPARISONS:
                print(k, np.round(np.array(report["all"][test][key][k]) * 100, 3))
