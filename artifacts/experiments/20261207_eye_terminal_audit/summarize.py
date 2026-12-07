"""Summarize repeated paired look draws, clustering by held-out parent game."""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MARGIN = -np.log(.99)


def stats(rows):
    # Each selected game contributes one terminal root. Average its paired look seeds before resampling.
    deltas = np.array([np.mean([x["delta"] for x in r["result"]]) for r in rows])
    u = np.array([np.mean([x["base_p"] for x in r["result"]]) for r in rows])
    eye = np.array([np.mean([x["eye_p"] for x in r["result"]]) for r in rows])
    changes = np.array([np.mean([x["changed_looks"] for x in r["result"]]) for r in rows])
    if not len(deltas):
        return None
    samples = np.random.default_rng(281244).integers(len(deltas), size=(30000, len(deltas)))
    boot = deltas[samples].mean(1)
    lower = float(np.quantile(boot, .05))
    return dict(games=len(rows), mean=float(deltas.mean()), median=float(np.median(deltas)), lower=lower,
                between_game_std=float(deltas.std(ddof=1)) if len(deltas) > 1 else None,
                p95=float(np.quantile(boot, .95)), above_noninferiority_bound=bool(lower >= -MARGIN),
                lower_geomean_ratio=float(np.exp(lower)), negative_games=int((deltas < 0).sum()),
                uniform_mean_terminal_prob=float(u.mean()), eye_mean_terminal_prob=float(eye.mean()),
                uniform_median_terminal_prob=float(np.median(u)), eye_median_terminal_prob=float(np.median(eye)),
                median_absolute_terminal_prob_difference=float(np.median(np.abs(eye - u))),
                average_changed_looks=float(changes.mean()),
                largest_losses=sorted(((row["game"], float(d)) for row, d in zip(rows, deltas)), key=lambda x: x[1])[:5])


def main():
    summary = {}
    for tag in ("step500", "step1000", "step1000_mixture"):
        file = HERE / (tag + ".json")
        if not file.exists():
            continue
        rows = json.loads(file.read_text())["rows"]
        sets = dict(live_gate_roots=[r for r in rows if r["live_panel"]],
                    monitor=[r for r in rows if r["split"] == "monitor"],
                    additional_monitor=[r for r in rows if r["split"] == "monitor" and not r["live_panel"]],
                    independent_dev=[r for r in rows if r["split"] == "dev"],
                    pooled=rows)
        summary[tag] = {name: stats(group) for name, group in sets.items()}
    print(json.dumps(summary, indent=2))
    (HERE / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
