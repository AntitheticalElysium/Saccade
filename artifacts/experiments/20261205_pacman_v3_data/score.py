"""Score exact same-start right-angle rollouts on the sealed v3 panel."""

import argparse
import json
from pathlib import Path

import numpy as np

from .jobs import RUN


def delta(a, b):
    move = np.asarray(a - b, dtype=float)
    move[..., 0] = (move[..., 0] + 112) % 224 - 112
    return move


def norm(a):
    return np.linalg.norm(a, axis=-1)


def aim(a, b):
    return (a * b).sum(-1) / np.maximum(norm(a) * norm(b), 1e-8)


def starts_and_targets(panel, arms):
    rows = panel["trials"]
    anchor = np.asarray([r["anchor"][:2] for r in rows], dtype=float)
    factual = {name: np.asarray([r["branches"][name]["states"] for r in rows]) for name in arms}
    return anchor, factual


def measure(panel, tracks):
    assert "turn" in tracks and "straight" in tracks
    names = tuple(tracks)
    anchor, factual = starts_and_targets(panel, names)
    n, horizon = len(anchor), panel["horizon"]
    exact = {name: rows[:, :, :2] for name, rows in factual.items()}
    directions = {name: delta(y[:, 0], anchor) for name, y in exact.items()}
    result = {"roots": n, "model_frames": horizon, "arms": {}}
    success = {}
    for arm, values in tracks.items():
        assert values.shape == (n, horizon, 2)
        steps = delta(values, np.concatenate((anchor[:, None], values[:, :-1]), axis=1))
        first = steps[:, 0]
        valid = np.isfinite(first).all(-1)
        stopped = valid & (norm(first) < 1.5)
        expected = directions[arm]
        ok_dir = valid & ~stopped & (aim(first, expected) >= .85)
        success[arm] = ok_dir
        other = directions["straight" if arm == "turn" else "turn"]
        wrong_direction = valid & ~stopped & ~ok_dir & (aim(first, other) >= .85)
        first_moving = valid & (norm(expected) > 2)
        obs = norm(delta(values, exact[arm]))
        report = {"first_direction_correct": int(ok_dir.sum()), "first_speed_px": float(np.median(norm(first)[valid])) if valid.any() else None,
                  "first_engine_speed_px": float(np.median(norm(expected)[first_moving])) if first_moving.any() else None,
                  "first_relative_speed": float(np.median((norm(first)[first_moving] / norm(expected)[first_moving]))) if first_moving.any() else None,
                  "first_detected": int(valid.sum()), "first_speed_comparable": int(first_moving.sum()),
                  "first_stopped": int(stopped.sum()), "first_alternate_direction": int(wrong_direction.sum()),
                  "first_engine_stopped": int((norm(expected) < 1.5).sum()),
                  "first_correctly_stopped": int((stopped & (norm(expected) < 1.5)).sum()),
                  "first_off_axis": int((valid & ~stopped & ~ok_dir & ~wrong_direction).sum()),
                  "within_8px": {str(h): int((obs[:, h - 1] <= 8).sum()) for h in (1, 5, 10, 16) if h <= horizon}}
        result["arms"][arm] = report
    result["both_first_directions_correct"] = int((success["turn"] & success["straight"]).sum())
    result["copy_previous_position_8px_at_first_turn"] = int((norm(directions["turn"]) <= 8).sum())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, default=RUN / "sealed_dev_panel.json")
    parser.add_argument("--positions", type=Path)
    parser.add_argument("--smoke", action="store_true", help="Check the scorer with truth and copying the previous position")
    args = parser.parse_args()
    panel = json.loads(args.panel.read_text())
    arms = ("turn", "straight", "release", "late")
    if args.smoke:
        anchor, factual = starts_and_targets(panel, arms)
        truth = measure(panel, {k: x[:, :, :2] for k, x in factual.items()})
        copy = measure(panel, {k: np.repeat(anchor[:, None], panel["horizon"], axis=1) for k in arms})
        assert truth["both_first_directions_correct"] == len(anchor)
        assert copy["both_first_directions_correct"] == 0
        print(json.dumps({"exact_engine": truth, "copy": copy}, indent=2))
        return
    if args.positions is None:
        parser.error("Provide --positions or --smoke")
    with np.load(args.positions, allow_pickle=False) as a:
        expected = np.array([(r["key"], str(r["frame"])) for r in panel["trials"]])
        if not np.array_equal(a["sites"].astype(str), expected):
            raise ValueError("Predicted trajectories must match the sealed keys and frame order")
        print(json.dumps(measure(panel, {k: a[k] for k in arms if k in a.files}), indent=2))


if __name__ == "__main__":
    main()
