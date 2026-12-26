"""If two things of a large maze had the same colour, would a motor have to tell them apart? No model: every pair of things in the 120 held-out recorded mazes
is treated as twins, at moments when both have been noticed and neither is in view (the teacher's labels for each: 20261225_free_questions/labels.py).

    python -P twins.py      # from this folder -> twins.txt
"""
from collections import deque
from pathlib import Path

import numpy as np

RUNS = Path.home() / ".cache/saccade_runs"


def far(layout, a):
    """Steps from a to every square, by the open ones."""
    d, queue = np.full(layout.shape, 999), deque([a])
    d[a] = 0
    while queue:
        s = queue.popleft()
        for q in ((0, 1), (1, 0), (0, -1), (-1, 0)):
            n = s[0] + q[0], s[1] + q[1]
            if 0 <= n[0] < 15 and 0 <= n[1] < 15 and layout[n] and d[n] == 999:
                d[n] = d[s] + 1
                queue.append(n)
    return d


rows, back, together = [], [], []
square = lambda xy: tuple((np.asarray(xy)[..., ::-1] / 2 + 7.5).astype(int).clip(0, 14).T)
for g in range(132, 142):
    lab, raw = np.load(RUNS / f"20261225_free_questions/any/labels-{g:05d}.npz"), np.load(RUNS / f"20261223_maze_judge/raw/raw-{g:05d}.npz")
    for j in range(24):
        if f"{j}_any" not in lab:
            continue
        teach, known, shown = lab[f"{j}_any"][:, :6], lab[f"{j}_seen"] > 0, raw[f"{j}_shown_pixels"][:1000] >= 25
        cam, rot, at, layout = raw[f"{j}_cam"][:1000, :2], raw[f"{j}_rot"][:1000].reshape(-1, 3, 3), raw[f"{j}_objects"][:, :2], raw[f"{j}_layout"] > 0
        ahead, touched = -rot[:, :2, 2], raw[f"{j}_touched"]
        last = np.stack([np.maximum.accumulate(np.where(touched >> o & 1, np.arange(1000), -1)) for o in range(6)], 1)      # when each was last touched
        met = np.stack([np.maximum.accumulate(np.where(shown[:, o], np.arange(1000), -1)) for o in range(6)], 1)              # when each was last seen
        for t in range(100, 1000, 10):
            here = square(cam[t])
            path = far(layout | (np.indices((15, 15)) == np.array(here)[:, None, None]).all(0), here)[square(at)]
            line = np.linalg.norm(at - cam[t], axis=1)
            for a in range(6):
                for b in range(a + 1, 6):
                    if not (known[t, a] and known[t, b]) or shown[t, a] or shown[t, b] or max(teach[t, a], teach[t, b]) > 5 or max(path[a], path[b]) > 900 or path[a] == path[b]:
                        continue
                    near, other = (a, b) if path[a] < path[b] else (b, a)
                    middle = (at[a] + at[b]) / 2 - cam[t]
                    turn = np.arctan2(ahead[t, 0] * middle[1] - ahead[t, 1] * middle[0], ahead[t] @ middle)
                    mid = (2 if turn > 0 else 3) if abs(turn) > 1.3 else 1 if abs(turn) < np.radians(9) else 4 if turn > 0 else 5
                    rows.append((teach[t, a] != teach[t, b], line[near] > line[other], mid == teach[t, near], np.linalg.norm(at[a] - at[b]), t))
                    if max(last[t, a], last[t, b]) >= 0 and last[t, a] != last[t, b]:         # one of them was touched last: the other is wanted
                        want, gone = (b, a) if last[t, a] > last[t, b] else (a, b)
                        back.append((t - last[t, gone], line[want] > line[gone], teach[t, a] != teach[t, b], met[t, want] < met[t, gone], last[t, want] >= 0))
        for a in range(6):
            for b in range(a + 1, 6):
                together.append((shown[:, a] & shown[:, b]).any())
r, k = np.array(rows, float), np.array(back, float)
out = [f"{len(r)} moments x pairs: both noticed, neither in view",
       f"the two ask for different commands: {100 * r[:, 0].mean():.0f}%",
       f"the nearer by the way is the farther in a straight line: {100 * r[:, 1].mean():.0f}% (where one question, `the nearest of them`, would choose wrongly)",
       f"heading for the middle of the two gives the right command: {100 * r[:, 2].mean():.0f}%; where the two ask for different ones: {100 * r[r[:, 0] > 0, 2].mean():.0f}%",
       f"they stand {np.median(r[:, 3]):.0f} m apart (median); once seen together in a picture: {100 * np.mean(together):.0f}% of the pairs",
       f"`the other one, not the one I touched last`: {len(k)} moments, {np.median(k[:, 0]):.0f} steps after the touch (median); the wanted one is the farther of the two: {100 * k[:, 1].mean():.0f}%, "
       f"after 64 steps {100 * k[k[:, 0] > 64, 1].mean():.0f}% of {int((k[:, 0] > 64).sum())}",
       f"   it is the one seen longest ago: {100 * k[:, 3].mean():.0f}%; " + "; ".join(f"{a}-{b} steps after the touch {100 * k[(k[:, 0] > a) & (k[:, 0] <= b), 3].mean():.0f}% of {int(((k[:, 0] > a) & (k[:, 0] <= b)).sum())}" for a, b in ((0, 64), (64, 256), (256, 1000))),
       f"   where neither the farther nor the longest unseen is the answer, and the two ask for different commands: {int(((k[:, 1] == 0) & (k[:, 3] == 0) & (k[:, 2] > 0)).sum())}; both had been touched before: {100 * k[:, 4].mean():.0f}%"]
print("\n".join(out))
Path("twins.txt").write_text("\n".join(out) + "\n")
