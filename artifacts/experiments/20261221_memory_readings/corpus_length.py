"""Corpus design reading 1: what each world length buys at a fixed budget. Data only, on the 312 law-study persistent
worlds (expert mix, corrected respawn). Per step: cells in the 7 x 9 view last seen in an EARLIER life (cross-life
returns: the spatial memory's job), cells last seen more than 256 steps ago in this life, never-seen cells, and
later-life damage events with damage already seen in an earlier life (the outcome memory's job). Cumulated over the
first L steps of each world and scaled to a fixed budget of B transitions (B / L worlds)."""

import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = Path.home() / ".cache/saccade_runs/20261220_law_demand/data"
LENGTHS = [500, 1000, 2500, 5000]
BUDGET = 2_560_000                                   # AP1 world 1's corpus size in transitions
R, C = 3, 4                                          # Classic's 7 x 9 view: rows +-3, columns +-4


def census(pos, life, valid, reward, done):
    T = len(life)
    seen_life = np.zeros((64 + 2 * R, 64 + 2 * C), np.int64)
    seen_t = np.full_like(seen_life, -10 ** 9)
    out = np.zeros((T, 5))                           # cross-life, old in-life (>256), never seen, later-life damage w/ evidence, later life
    dmg_lives = set()
    first_life = None
    for t in range(T):
        if not valid[t]:
            continue
        L = int(life[t])
        first_life = L if first_life is None else first_life
        y, x = int(pos[t, 0]) + R, int(pos[t, 1]) + C
        w_life, w_t = seen_life[y - R:y + R + 1, x - C:x + C + 1], seen_t[y - R:y + R + 1, x - C:x + C + 1]
        never = w_life == 0
        earlier = (~never) & (w_life < L)
        old = (~never) & (w_life == L) & (t - w_t > 256)
        out[t, :3] = earlier.sum(), old.sum(), never.sum()
        out[t, 4] = L > first_life
        if reward[t] < -0.01 and not done[t]:
            out[t, 3] = (L > first_life) and any(l < L for l in dmg_lives)
            dmg_lives.add(L)
        w_life[...] = L
        w_t[...] = t
    return out


rows = []
for g in range(28, 41):
    m = np.load(DATA / f"meta{g}.npz")
    for j in range(24):
        v = m["valid"][j]
        rows.append(census(m["pos"][j], m["life"][j], v, m["reward"][j], m["done"][j])[v])
res = {"worlds": len(rows), "budget": BUDGET, "by_length": {}}
for L in LENGTHS:
    per = np.stack([r[:L].sum(0) for r in rows if len(r) >= L])   # per world, first L steps
    n = BUDGET / L
    res["by_length"][L] = dict(
        worlds_at_budget=int(n),
        later_life_share=float(per[:, 4].mean() / L),
        cross_life_cells_per_step=float(per[:, 0].mean() / L),
        old_in_life_cells_per_step=float(per[:, 1].mean() / L),
        new_cells_per_step=float(per[:, 2].mean() / L),
        damage_with_earlier_life_evidence_per_world=float(per[:, 3].mean()),
        totals_at_budget=dict(cross_life_cells=float(n * per[:, 0].mean()), damage_with_evidence=float(n * per[:, 3].mean()),
                              first_life_transitions=float(n * (L - per[:, 4].mean())), distinct_maps=int(n)))
(HERE / "corpus_length.json").write_text(json.dumps(res, indent=1) + "\n")
for L, r in res["by_length"].items():
    t = r["totals_at_budget"]
    print(L, "maps", r["worlds_at_budget"], "later-life", round(r["later_life_share"], 3), "cross-life cells/step",
          round(r["cross_life_cells_per_step"], 2), "old in-life", round(r["old_in_life_cells_per_step"], 2), "new", round(r["new_cells_per_step"], 2),
          "| totals: cross-life cells", f"{t['cross_life_cells']:.3g}", "damage w/ evidence", f"{t['damage_with_evidence']:.3g}",
          "first-life transitions", f"{t['first_life_transitions']:.3g}")
