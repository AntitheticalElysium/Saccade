"""Reconstruct every sampled pose and check the paired denominators independently."""

import json

import numpy as np

from .common import OUT


def check(path):
    with np.load(path) as f:
        common = [
            "episode",
            "h",
            "policy",
            "driver",
            "draw",
            "step",
            "actual_step",
            "pose_match",
            "trajectory_match",
            "archive",
            "judge_valid",
        ]
        z = {k: f[k] for k in common}
        count = len(z["h"])
        assert all(len(f[k]) == count for k in f.files)
        keys = np.rec.fromarrays(
            [z[k] for k in ("episode", "policy", "driver", "draw")], names="episode,policy,driver,draw"
        )
        labels, inv = np.unique(keys, return_inverse=True)
        different = 0
        endpoint_correct = 0
        for i in range(len(labels)):
            select = np.flatnonzero(inv == i)
            select = select[np.argsort(z["h"][select])]
            np.testing.assert_array_equal(z["h"][select], np.arange(1, 33))
            err = np.cumsum(z["step"][select] - z["actual_step"][select], axis=0)
            match = (err == 0).all(1)
            np.testing.assert_array_equal(match, z["pose_match"][select])
            np.testing.assert_array_equal(np.logical_and.accumulate(match), z["trajectory_match"][select])
            different += int((err != 0).any(1).sum())
            endpoint_correct += int(match[-1])
            if labels[i]["policy"] in ("record", "engine"):
                assert not err.any()
        ranks = [name[: -len("_camera_t")] for name in f.files if name.endswith("_camera_t")]
        for k in ranks:
            mask = f[k + "_evaluated"]
            x = f[k + "_correct_known"]
            assert np.all(x[mask] >= 0) and np.all(x[mask] <= z["archive"][mask])
            assert np.isfinite(f[k + "_rgb"]).all() and np.isfinite(f[k + "_fine_rgb"]).all()
        return dict(
            trajectories=len(labels),
            steps=count,
            distinct_roots=len(np.unique(z["episode"])),
            steps_off_original=sum((z["policy"] != "engine") & ~z["pose_match"]).item(),
            all_endpoints_reconstructed=True,
            known_cell_bounds=True,
            emitted_heads=ranks,
        )


def main():
    (OUT / "verified_tapes.json").write_text(
        json.dumps({f.stem: check(f) for f in sorted(OUT.glob("dream_*.npz"))}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
