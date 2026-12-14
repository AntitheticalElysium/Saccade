"""Stress-test the paired winner against horizon, unequal episode lengths, and reader ceilings."""

import json

import numpy as np

from .common import OUT
from .report import estimate


def concentration(x, y, n, episodes):
    labels, ix = np.unique(episodes, return_inverse=True)
    a, b, total = [np.bincount(ix, weights=val, minlength=len(labels)) for val in (x, y, n)]
    count = total > 0
    if count.sum() < 2:
        return None
    change = (a[count] - b[count]) / total[count]
    leaveout = (a.sum() - b.sum() - a[count] + b[count]) / (total.sum() - total[count])
    return dict(
        scored=int(count.sum()),
        numerator=float(a.sum() - b.sum()),
        largest_fraction=float(total.max() / total.sum()),
        positive=int((change > 0).sum()),
        negative=int((change < 0).sum()),
        episode_mean_pp=float(change.mean() * 100),
        omit_one_min_pp=float(100 * leaveout.min()),
        omit_one_max_pp=float(100 * leaveout.max()),
    )


def paired_summary(arrays):
    result = {}
    for key, mode in [("conditioned", "visual"), ("native", "none")]:
        compact = arrays["mub_min_" + mode + "_correct_known"].astype(float)
        ridge = arrays["ridge_" + mode + "_correct_known"].astype(float)
        differences = compact - ridge
        noise = arrays["mub_min_" + mode + "_reference_correct_known"].astype(float) - arrays[
            "ridge_" + mode + "_reference_correct_known"
        ].astype(float)
        for policy in ("sample", "native_sample", "engine", "record"):
            on = (arrays["policy"] == policy) & arrays["judge_valid"]
            if not on.any():
                continue
            for stratum, keep in [
                ("all", on),
                ("early", on & (arrays["h"] <= 8)),
                ("late", on & (arrays["h"] > 16)),
                ("low", on & (arrays["load"] <= 256)),
                ("high", on & (arrays["load"] > 256)),
                ("off_path", on & ~arrays["pose_match"]),
                ("same_pose", on & arrays["pose_match"]),
                ("ridge_driver", on & (arrays["driver"] == "ridge")),
                ("compact_driver", on & (arrays["driver"] == "mub_min")),
            ]:
                if not keep.any():
                    continue
                labels = arrays["episode"][keep]
                support = arrays["archive"][keep]
                if not support.sum():
                    continue
                x, y = compact[keep], ridge[keep]
                error_did = differences[keep] - noise[keep]
                result[f"{key}/{policy}/{stratum}"] = dict(
                    paired=estimate(x, y, support, labels),
                    sensitivity=concentration(x, y, support, labels),
                    gap_minus_earlier_reader_difference=estimate(error_did, np.zeros_like(x), support, labels),
                )
    return result


def aggregate():
    cohorts = {}
    for path in sorted(OUT.glob("dream_*.npz")):
        _, seed, panel, _, _, *more = path.stem.split("_")
        category = "shared" if more else "trained"
        with np.load(path) as a:
            values = {
                k: a[k]
                for k in a.files
                if k in ("policy", "episode", "archive", "load", "h", "judge_valid", "pose_match", "driver")
                or k.endswith("correct_known")
                and k.startswith(("mub_min_visual_", "mub_min_none_", "ridge_none_", "ridge_visual_"))
            }
        for subset in (panel, "combined"):
            cohorts.setdefault(category + "/" + subset, []).append(values)
    return {
        group: paired_summary({k: np.concatenate([t[k] for t in tapes]) for k in tapes[0]})
        for group, tapes in cohorts.items()
    }


if __name__ == "__main__":
    result = aggregate()
    (OUT / "robustness.json").write_text(json.dumps(result, indent=1, allow_nan=False) + "\n")
