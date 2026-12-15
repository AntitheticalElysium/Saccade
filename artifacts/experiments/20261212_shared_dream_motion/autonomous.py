"""Compare two genuinely self-fed driver branches with common random draws and separate paths."""

import json
from collections import defaultdict

import numpy as np

from .common import CAM, OUT
from .report import estimate


def summaries(values):
    episodes = np.asarray([row["episode"] for row in values])
    result = {}
    outcomes = (
        "end_pose",
        "exact_path",
        "steps_agree",
        "ended",
        "absolute_pose_error",
        "visual_consistency",
        "both_readers_end",
        "camera_match_game",
        "actual_pixel",
        "endpoint16",
        "real_motion16",
    )
    for key in outcomes:
        paired = np.array([row[key] for row in values])
        delta = estimate(paired[:, 0], paired[:, 1], np.ones(len(values)), episodes, key == "actual_pixel")
        if key == "absolute_pose_error":
            delta["delta"] /= 100
            delta["ci"] = [x / 100 for x in delta["ci"]]
        result[key] = delta
    return result


def audit(path):
    with np.load(path) as archive:
        values = dict(archive)
    groups = defaultdict(list)
    for writer in ("ridge", "mub_min"):
        common = (values["driver"] == writer) & (values["draw"] == 0)
        for episode in np.unique(values["episode"]):
            arms = {}
            action = None
            for condition, policy in [("visual", "sample"), ("none", "native_sample")]:
                sel = np.flatnonzero(common & (values["episode"] == episode) & (values["policy"] == policy))
                ix = sel[np.argsort(values["h"][sel])]
                assert len(ix) == 32
                if action is None:
                    action = values["action"][ix]
                np.testing.assert_array_equal(action, values["action"][ix])
                predicted = values["step"][ix]
                true = values["actual_step"][ix]
                assert np.array_equal(values["pose_match"][ix], (np.cumsum(predicted - true, axis=0) == 0).all(1))
                motion = values["pose_match"][ix]
                prefix = writer + "_" + condition + "_"
                camera = CAM.DELTA[values[prefix + "camera_t"][ix]]
                terrain = CAM.DELTA[values[prefix + "camera_c"][ix]]
                camera_end = camera.sum(0)
                path_end = predicted.sum(0)
                consistent = (camera == predicted).all(1)
                # Same real target footage for both branches, including divergent positions.
                # This is a trajectory replay score rather than a counterfactual image metric.
                arms[condition] = {
                    "end_pose": motion[-1],
                    "endpoint16": motion[15],
                    "exact_path": motion.all(),
                    "real_motion16": (predicted[:16] == true[:16]).all(1).mean(),
                    "steps_agree": (predicted == true).all(1).mean(),
                    "absolute_pose_error": np.abs(path_end - true.sum(0)).sum(),
                    "visual_consistency": consistent.mean(),
                    "both_readers_end": np.array_equal(camera_end, path_end)
                    and np.array_equal(terrain.sum(0), path_end),
                    "camera_match_game": (camera == true).all(1).mean(),
                    "actual_pixel": values[prefix + "rgb"][ix].mean(),
                    "ended": values["ended"][ix].any(),
                }
            groups[writer].append(
                dict(
                    episode=episode,
                    **{key: [float(arms["visual"][key]), float(arms["none"][key])] for key in arms["visual"]},
                )
            )
    return groups


def main():
    groups = defaultdict(list)
    for f in sorted(OUT.glob("dream_*_visual_none.npz")):
        panel = f.stem.split("_")[2]
        for writer, rows in audit(f).items():
            for name in (panel, "combined"):
                groups[f"{name}/{writer}"].extend(rows)
                groups[f"{name}/both"].extend(rows)
    summary = {k: summaries(rows) for k, rows in groups.items()}
    (OUT / "own_path.json").write_text(json.dumps(summary, indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
