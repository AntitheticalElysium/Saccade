"""Price the archived P1.5 chooser against uniform windows on identical coarse frames.

Use only the first generated frame, so both eyes can be scored on the same
physical sample without conditioning on its later gaze-dependent history.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

HERE = Path(__file__).resolve().parent
HISTORY_BANK = HERE.parent / "20261114_s2_harness/dev_bank_h16.npz"
HEALTH = (7, 0)


def compare(cells, fix, episode, rng):
    possible = sliding_window_view(cells, (3, 3), axis=(-2, -1)).any(axis=(-2, -1))
    eligible = possible.any(axis=(-2, -1))
    rows = np.flatnonzero(eligible)
    observed = possible[rows, fix[rows, 0] - 1, fix[rows, 1] - 1]
    expected = possible[rows].mean(axis=(1, 2))
    delta = observed - expected
    ids, inverse = np.unique(episode[rows], return_inverse=True)
    totals = np.bincount(inverse, weights=delta)
    counts = np.bincount(inverse)
    samples = rng.integers(len(ids), size=(5000, len(ids)))
    boot = totals[samples].sum(1) / counts[samples].sum(1)
    return {
        "eligible_draws": len(rows),
        "episodes": len(ids),
        "chooser": float(observed.mean()),
        "uniform": float(expected.mean()),
        "difference_pp": float(100 * delta.mean()),
        "ci95_pp": (100 * np.quantile(boot, [0.025, 0.975])).tolist(),
    }


def panel(archive, rows, selection, rng):
    with np.load(archive) as saved:
        assert len(saved["m_fix"]) == len(rows)
        fix = saved["m_fix"][selection, :, 0].reshape(-1, 2)
        grid = saved["m_grid"][selection, :, 1].reshape(-1, 7, 9)
        hud = saved["m_hud"][selection, :, :2, 0].reshape(-1, 2)
        episode = np.repeat(rows[selection, 0], saved["m_fix"].shape[1])
    assert ((1 <= fix) & (fix <= 7)).all()
    health = np.zeros((len(grid), 9, 9), dtype=bool)
    health[:, HEALTH[0], HEALTH[1]] = True
    y, x = np.indices((7, 9))
    adjacent = np.abs(y - 3) + np.abs(x - 4) == 1
    cells = {
        "visible_entity": np.pad(grid > 0, ((0, 0), (0, 2), (0, 0))),
        "adjacent_zombie": np.pad((grid == 1) & adjacent, ((0, 0), (0, 2), (0, 0))),
        "health_any": health,
        "health_when_read_drop": health & (hud[:, 1] < hud[:, 0])[:, None, None],
    }
    frequency = np.bincount((fix[:, 0] - 1) * 7 + fix[:, 1] - 1, minlength=49) / len(fix)
    mass = frequency[frequency > 0]
    return {"starts": len(selection), "draws": len(fix), "marginal_entropy_bits": float(-mass @ np.log2(mass)),
            "coverage": {name: compare(mask, fix, episode, rng) for name, mask in cells.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).with_suffix(".json"))
    args = parser.parse_args()
    rng = np.random.default_rng(20261123)
    with np.load(HISTORY_BANK) as bank:
        random = bank["rows"][bank["sample"]]
    with np.load(HERE / "bank_competent.npz") as bank:
        competent, use = bank["rows"], np.flatnonzero(bank["kind"] == 0)
    result = {
        "random_play_histories": panel(HERE / "model.npz", random, np.arange(len(random)), rng),
        "competent_histories_random_action_plans": panel(HERE / "model_competent.npz", competent, use, rng),
        "uniform_window_entropy_bits": float(np.log2(49)),
    }
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
