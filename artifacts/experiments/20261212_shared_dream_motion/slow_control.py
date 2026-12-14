"""Contrast the writers within both fixed slow worlds at each seed, then re-pair by episode."""

import json

import numpy as np

from .common import CAM, OUT
from .report import estimate


def pooled(rows):
    return {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}


def summary(rows):
    d = pooled(rows)
    scores = {}
    for arm in ("ridge", "mub_min"):
        for variant in ("none", "visual"):
            prefix = arm + "_" + variant + "_"
            got = (CAM.DELTA[d[prefix + "camera_t"]] == d["step"]).all(1)
            scores[arm, variant] = {
                "recalled": (d[prefix + "correct_known"].astype(float), d["archive"]),
                "camera": (got.astype(float), np.ones(len(got))),
                "pixels": (d[prefix + "rgb"].astype(float) * d["pose_match"], d["pose_match"]),
                "archived_pixels": (
                    d[prefix + "archive_rgb"].astype(float) * d["pose_match"],
                    d["archive"] * d["pose_match"],
                ),
            }
    result = {}
    for policy in ["sample", "native_sample", "record"]:
        use = (d["policy"] == policy) & d["judge_valid"]
        eps = d["episode"][use]
        for metric in scores["ridge", "visual"]:
            (r, n), (c, _), (rn, _), (cn, _) = [
                scores[arm, variant][metric] for variant in ("visual", "none") for arm in ("ridge", "mub_min")
            ]
            rel = "pixels" in metric
            base = rn if rel else np.zeros_like(rn)
            result[policy + "/" + metric] = {
                "new": estimate(c[use], r[use], n[use], eps, rel),
                "native": estimate(cn[use], rn[use], n[use], eps, rel),
                "change": estimate((base + c - r - cn + rn)[use], base[use], n[use], eps, rel),
            }
    return result


def main():
    report = {}
    groups = {}
    for world in ("ridge", "mub_min"):
        for seed in (73034, 94673):
            path = OUT / f"dream_{seed}_replicate_visual_none_slow_{world}.npz"
            if not path.exists():
                continue
            with np.load(path) as z:
                data = dict(z)
            for k in (f"{world}_{seed}", world, "combined"):
                groups.setdefault(k, []).append(data)
    for k, rows in groups.items():
        report[k] = summary(rows)
    if len(groups["combined"]) == 4:
        report["slow_training_dependence"] = {}
        for policy in ("sample", "native_sample", "record"):
            counts = []
            for arm in ("ridge", "mub_min"):
                d = pooled(groups[arm])
                use = d["policy"] == policy
                ep, ix = np.unique(d["episode"][use], return_inverse=True)
                delta = d["mub_min_visual_correct_known"][use].astype(float) - d["ridge_visual_correct_known"][use]
                counts.append((ep, np.bincount(ix, weights=delta), np.bincount(ix, weights=d["archive"][use])))
            np.testing.assert_array_equal(counts[0][0], counts[1][0])
            boot = np.random.default_rng(41644).integers(len(ep), size=(4500, len(ep)))
            (e, a, n), (_, b, m) = counts
            good = (n[boot].sum(1) > 0) & (m[boot].sum(1) > 0)
            pick = boot[good]
            samples = 100 * (b[pick].sum(1) / m[pick].sum(1) - a[pick].sum(1) / n[pick].sum(1))
            report["slow_training_dependence"][policy] = dict(
                delta=100 * (b.sum() / m.sum() - a.sum() / n.sum()),
                ci=np.quantile(samples, [0.025, 0.975]).tolist(),
            )
    (OUT / "slow_control.json").write_text(json.dumps(report, indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
