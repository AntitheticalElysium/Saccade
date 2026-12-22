"""What the maze player shows a learner, by its share of random actions: the coverage check Craftax's corpus gets. Data only.
    PYTHONPATH=<the maze arm> python -P census.py"""
import numpy as np
from saccade import data as D, train as TR
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[3]; eps = [e for g in range(2, 40) for e in torch.load(ROOT / f"artifacts/maze_v1/shard-{g:06d}.pt", weights_only=False, mmap=True)["episodes"]]
print(f"{len(eps)} mazes\n{'random share':>14s}{'steps':>9s}{'stand still':>13s}{'turn in place':>15s}{'pressed forward,':>18s}{'turned back':>13s}{'rewards /1,000':>16s}\n{'':>51s}{'moved < 10 cm':>18s}{'in 10 steps':>13s}")
for p in (0., .05, .1, .25, None):
    q = [e for e in eps if p is None or abs(e["epsilon"] - p) < 1e-6]; a = np.concatenate([e["actions_taken"].numpy() for e in q]); m = np.concatenate([e["geometry"].numpy()[1:, -3:] for e in q]); r = sum(float(e["rewards"].sum()) for e in q)
    prev = np.concatenate([np.r_[0, e["geometry"].numpy()[1:-1, -3]] for e in q]); f = np.isin(a, (1, 4, 5)); yaw = np.concatenate([np.abs(np.convolve(e["geometry"].numpy()[1:, -1], np.ones(10), "same")) for e in q])
    print(f"{'all' if p is None else p:>14}{len(a):9d}{100 * (a == 0).mean():12.1f}%{100 * np.isin(a, (2, 3)).mean():14.1f}%{100 * (f & (m[:, 0] < .1)).sum() / f.sum():17.2f}%{100 * (yaw > 2.6).mean():12.1f}%{1000 * r / len(a):16.1f}   (of those, already moving the step before: {(f & (m[:, 0] < .1) & (prev > .2)).sum()})")
lab = np.load(ROOT / "artifacts/eda/s0/s0_dev_labels.npz"); keep = np.ones(len(lab["s_pos"]), bool); end = np.cumsum(lab["ep_T"] + 1) - 1; keep[end] = False; s = np.nonzero(keep)[0]; mv = np.isin(lab["t_action"], (1, 2, 3, 4)); still = (lab["s_pos"][s + 1] == lab["s_pos"][s]).all(1); print(f"Craftax: {100 * (mv & still).sum() / mv.sum():.1f}% of moves are blocked")
