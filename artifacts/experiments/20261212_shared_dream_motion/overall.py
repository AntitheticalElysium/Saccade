"""Pooled evidence supplementary to the prespecified per-seed and per-cohort comparisons."""

import json

import numpy as np

from .common import CAM, OUT
from .report import estimate

MAIN = ["ridge_visual", "ridge_none", "mub_min_visual", "mub_min_none"]
FIELDS = [
    "h",
    "episode",
    "policy",
    "driver",
    "archive",
    "new",
    "changed",
    "appeared",
    "vanished",
    "mobs",
    "judge_valid",
    "pose_match",
    "trajectory_match",
    "step",
    "actual_step",
    "ended",
    "draw",
    "load",
]
TERMS = [
    "camera_t",
    "camera_c",
    "correct_known",
    "conf",
    "reference_correct_known",
    "fine_rgb",
    "rgb",
    "actual_correct",
    "mob_rgb",
    "new_rgb",
    "archive_rgb",
    "reward_nll",
    "vanished_rgb",
    "appeared_rgb",
    "fresh_change_correct",
]


def score(data, arm):
    def get(name):
        return data[arm + "_" + name].astype(float)

    def dist(name):
        return (CAM.DELTA[data[arm + "_" + name]] == data["step"]).all(1)

    ones = np.ones(len(data["h"]))
    pos = data["pose_match"]
    camera = dist("camera_t")
    terms = {
        "camera": (camera, ones, False),
        "agreement_unconditional": (camera & dist("camera_c") & data[arm + "_conf"], ones, False),
        "coverage": (get("conf"), ones, False),
        "terrain_archive": (get("correct_known"), data["archive"], False),
        "terrain_reference": (get("reference_correct_known"), data["archive"], False),
        "terrain_factual": (get("actual_correct") * pos, 63 * pos, False),
        "change_factual": (get("fresh_change_correct") * pos, data["changed"] * pos, False),
        "pixels": (get("rgb") * pos, pos, True),
        "all_replay_pixels": (get("rgb"), ones, True),
        "fine": (get("fine_rgb") * pos, pos, True),
        "reward": (get("reward_nll") * data["trajectory_match"], data["trajectory_match"], True),
    }
    for field, count in [
        ("archive_rgb", "archive"),
        ("mob_rgb", "mobs"),
        ("new_rgb", "new"),
        ("appeared_rgb", "appeared"),
        ("vanished_rgb", "vanished"),
    ]:
        terms[field] = get(field) * pos, data[count] * pos, True
    return terms


def summarize(data):
    metrics = {k: score(data, k) for k in MAIN}
    desc = {}
    for policy in ("sample", "native_sample", "engine", "record"):
        active = (data["policy"] == policy) & data["judge_valid"]
        if not active.any():
            continue
        for subset, scope in [
            ("all", active),
            ("late", active & (data["h"] > 16)),
            ("different_move", active & (data["step"] != data["actual_step"]).any(1)),
            ("off_pose", active & ~data["pose_match"]),
            ("above_256", active & (data["load"] > 256)),
            ("first_draw", active & (data["draw"] == 0)),
        ]:
            if not scope.any():
                continue
            row = {}
            for metric in metrics[MAIN[0]]:
                if subset != "all" and metric not in (
                    "camera",
                    "terrain_archive",
                    "pixels",
                    "archive_rgb",
                    "mob_rgb",
                ):
                    continue
                values = [metrics[k][metric][0][scope].astype(float) for k in MAIN]
                ridge, base, compact, other = values
                n, rel = metrics[MAIN[0]][metric][1:]
                n = n[scope].astype(float)
                labels = data["episode"][scope]
                if n.sum() == 0:
                    continue
                zero = base if rel else np.zeros_like(base)
                row[metric] = {
                    "compact_vs_ridge": estimate(compact, ridge, n, labels, rel),
                    "native_gap": estimate(other, base, n, labels, rel),
                    "ridge_effect": estimate(ridge, base, n, labels, rel),
                    "compact_effect": estimate(compact, other, n, labels, rel),
                    "interaction": estimate(zero + (compact - ridge) - (other - base), zero, n, labels, rel),
                }
            desc[policy + "/" + subset] = row
    return desc


def main():
    keys = FIELDS + [f"{arm}_{suffix}" for arm in MAIN for suffix in TERMS]
    summaries = {}
    for mode in ("own", "shared"):
        files = [f for f in sorted(OUT.glob("dream_*.npz")) if ("_slow_" in f.stem) == (mode == "shared")]
        if not files:
            continue
        stats = []
        for file in files:
            with np.load(file) as z:
                stats.append({k: z[k] for k in keys})
        arrays = {k: np.concatenate([x[k] for x in stats]) for k in keys}
        summaries[mode] = summarize(arrays)
        summaries[mode]["files"] = [f.name for f in files]
    (OUT / "overall.json").write_text(json.dumps(summaries, indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
