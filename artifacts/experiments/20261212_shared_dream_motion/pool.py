"""Pool two continuation seeds with paired episode resampling, retaining role and cohort."""

import json

import numpy as np

from .common import CAM, OUT
from .report import estimate


def main():
    choice = json.load(open(OUT / "selected.json"))["candidate"]
    out = {}
    for panel in ("ordinary", "load", "replicate"):
        for mode in ("own", "fixed"):
            files = []
            for seed, slow in (
                [(s, w) for s in (73034, 94673) for w in ("ridge", "mub_min")]
                if mode == "fixed"
                else [(73034, None), (94673, None)]
            ):
                tail = ("_slow_" + slow) if mode == "fixed" else ""
                f = OUT / f"dream_{seed}_{panel}_{choice}_none{tail}.npz"
                if f.exists():
                    files.append(f)
            if len(files) != (4 if mode == "fixed" else 2):
                continue
            loaded = []
            for f in files:
                with np.load(f) as z:
                    loaded.append(dict(z))
            a = {k: np.concatenate([r[k] for r in loaded]) for k in loaded[0]}
            eps = a["episode"]
            cmp = "mub_min_" + choice
            ref = "ridge_" + choice

            def score(k, metric):
                ep_pose = a["pose_match"]
                ones = np.ones_like(ep_pose, dtype=float)
                if metric == "known":
                    return a[k + "_correct_known"].astype(float), a["archive"], False
                if metric == "ceiling":
                    return a[k + "_reference_correct_known"].astype(float), a["archive"], False
                if metric == "pixel":
                    return a[k + "_rgb"] * ep_pose, ep_pose, True
                if metric == "camera":
                    return (CAM.DELTA[a[k + "_camera_t"]] == a["step"]).all(1).astype(float), ones, False
                if metric == "confident_camera":
                    return (
                        (((CAM.DELTA[a[k + "_camera_t"]] == a["step"]).all(1)) & a[k + "_conf"]).astype(float),
                        ones,
                        False,
                    )
                count = {
                    "archive_rgb": "archive",
                    "mob_rgb": "mobs",
                    "vanished_rgb": "vanished",
                    "new_rgb": "new",
                }.get(metric)
                if count:
                    return a[k + "_" + metric] * ep_pose, ep_pose * a[count], True
                if metric == "fine_rgb":
                    return a[k + "_fine_rgb"] * ep_pose, ep_pose, True
                raise KeyError(metric)

            pairs = [("writer", cmp, ref), ("native_writer", "mub_min_none", "ridge_none")] + [
                (w + "_scene", w + "_" + choice, w + "_none") for w in ("ridge", "mub_min")
            ]
            for s in ("global", "innovation", "centered", "rigid", "stationary"):
                if choice != s and "ridge_" + s + "_rgb" in a:
                    pairs.append((s, "ridge_" + choice, "ridge_" + s))
            if "ridge_cleared_rgb" in a:
                pairs += [(w + "_evidence", w + "_" + choice, w + "_cleared") for w in ("ridge", "mub_min")]
            for policy in ("sample", "native_sample", "record", "engine"):
                original = (a["policy"] == policy) & a["judge_valid"]
                if not original.any():
                    continue
                block = {}
                for label, first, second in pairs:
                    mask = original & a[first + "_evaluated"] & a[second + "_evaluated"]
                    if not mask.any():
                        continue
                    result = {}
                    for metric in (
                        "known",
                        "camera",
                        "confident_camera",
                        "pixel",
                        "archive_rgb",
                        "mob_rgb",
                        "vanished_rgb",
                        "new_rgb",
                        "fine_rgb",
                        "ceiling",
                    ):
                        x, n, rel = score(first, metric)
                        y, _, _ = score(second, metric)
                        result[metric] = estimate(x[mask], y[mask], n[mask], eps[mask], rel)
                    block[label] = result
                paired = {}
                for metric in ("known", "camera", "pixel", "archive_rgb"):
                    x, n, rel = score(cmp, metric)
                    r = score(ref, metric)[0]
                    y = score("mub_min_none", metric)[0]
                    s = score("ridge_none", metric)[0]
                    diff = x - r - y + s
                    base = s if rel else np.zeros_like(s)
                    paired[metric] = estimate(
                        (base + diff)[original], base[original], n[original], eps[original], rel
                    )
                block["interaction"] = paired
                out[f"{mode}/{panel}/{policy}"] = block
    (OUT / "pooled.json").write_text(json.dumps(out, indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
