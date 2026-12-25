"""How often does a decision in a large maze need one remembered fact, a fact that depends on another, or many at once? No model: the scripted teacher and
two that forget (20261225_free_questions/labels.py), on 120 held-out recorded mazes, asked at every moment for each of the six things.

    python -P mazes.py      # from this folder -> mazes.txt

A decision needs what a teacher forgets when forgetting it changes its command. It is a lower bound: with six commands, two different plans often begin alike.
"""
import sys
from pathlib import Path

import numpy as np

RUNS = Path.home() / ".cache/saccade_runs"
rows, near = [], []
for g in range(132, 142):
    lab, raw = np.load(RUNS / f"20261225_free_questions/any/labels-{g:05d}.npz"), np.load(RUNS / f"20261223_maze_judge/raw/raw-{g:05d}.npz")
    for j in range(24):
        if f"{j}_any" not in lab:
            continue
        full, things, layout = np.split(lab[f"{j}_any"], 3, 1)           # [1000, 6] each: remembers all; things for 64 steps; walls and searched squares for 64
        known, shown, cam, rot, at = lab[f"{j}_seen"] > 0, raw[f"{j}_shown_pixels"][:1000] >= 25, raw[f"{j}_cam"][:1000, :2], raw[f"{j}_rot"][:1000].reshape(-1, 3, 3), raw[f"{j}_objects"][:, :2]
        ahead, want = -rot[:, :2, 2], at[None] - cam[:, None]
        turn = np.arctan2(ahead[:, None, 0] * want[..., 1] - ahead[:, None, 1] * want[..., 0], (ahead[:, None] * want).sum(-1))
        line = np.where(np.abs(turn) > 1.3, np.where(turn > 0, 2, 3), np.where(np.abs(turn) < np.radians(9), 1, np.where(turn > 0, 4, 5)))      # as if no wall stood between
        last = np.where(shown, np.arange(1000)[:, None], -1)
        age = np.arange(1000)[:, None] - np.maximum.accumulate(last, 0)
        ok = full < 6
        for o in range(6):
            rows.append(np.stack([full[:, o], things[:, o], layout[:, o], line[:, o], known[:, o], shown[:, o], np.minimum(age[:, o], 1001), np.linalg.norm(want[:, o], axis=1), ok[:, o], np.arange(1000)], 1))
        c = raw[f"{j}_colours"]
        near.append(np.sort(np.linalg.norm(c[:, None] - c[None], axis=-1)[np.triu_indices(6, 1)])[0])
f, t, l, s, known, shown, age, dist, ok, step = np.concatenate(rows).T
ok, known, shown = ok > 0, known > 0, shown > 0
out = []
say = lambda *a: (print(*a), out.append(" ".join(map(str, a))))
share = lambda m, of: f"{100 * (m & of).sum() / of.sum():5.1f}%"
hidden = ok & known & ~shown
explore = ok & ~known
say(f"{ok.sum()} decisions: the thing in view {share(shown & known, ok)}, noticed before and out of view {share(hidden, ok)}, never noticed {share(explore, ok)}")
say(f"\nThe thing is out of view ({hidden.sum()}); median distance {np.median(dist[hidden]):.0f} m, last seen {np.median(age[hidden]):.0f} steps ago")
say("  straight at it is the right command             ", share(f == s, hidden))
say("  the way matters: walls make the command another  ", share(f != s, hidden))
say("  forgetting where it is after 64 steps changes it  ", share(f != t, hidden))
say("  forgetting the walls after 64 steps changes it    ", share(f != l, hidden))
far = hidden & (age > 64)
say(f"  of those last seen over 64 steps ago ({share(far, hidden)} of them): the place changes it {share(f != t, far)}, the walls {share(f != l, far)}")
say(f"\nThe thing was never noticed ({explore.sum()})")
say("  forgetting the walls and searched squares after 64 steps changes it", share(f != l, explore))
for a, b in ((0, 100), (100, 300), (300, 1000)):
    m = explore & (step >= a) & (step < b)
    say(f"    steps {a}-{b}: {share(f != l, m)} of {m.sum()}")
say(f"\nThings that look alike: the two closest colours of a maze are {np.median(near):.2f} apart (median; RGB, 0 to 1), under 0.1 in {100 * np.mean(np.array(near) < 0.1):.0f}% of the {len(near)} mazes, under 0.2 in {100 * np.mean(np.array(near) < 0.2):.0f}%")
Path("mazes.txt").write_text("\n".join(out) + "\n")
