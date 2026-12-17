# Results: can Classic give memory something to learn? (12-17)

Plan and limits in [PLAN.md](PLAN.md). Players: support-v2's (the PPO expert, ε-noise 0.1 / 0.25 / 0.5 / 1.0). No model
trained or read. The patched game with standard laws matches the package step for step (`laws.py`, 4 worlds to death);
changed laws take effect (water at 3 gives +3; a 10-step hunger clock drops food at steps 11, 22, 33...).

## C. Recurrence in AP1's own corpus (`recurrence.py`, `run/recurrence.json`; support-v2 TRAIN, 8,069 lives)

Lives are short: 317 steps on average (ε 0.1: 668; 0.25: 273; 0.5: 180; 1.0: 143).

| Consequence | Lives with 1+ | with 2+ | Per life | First to second: median, > 64, > 256 | Amount visible |
|---|---|---|---|---|---|
| Hunger / thirst / fatigue tick | 100% | 91-98% | 7-11 | 21-49 steps, 0-12%, 0% | — |
| Health recovery tick | 80% | 60% | 5.4 | 26, 1%, 0% | — |
| Zombie hit | 98% | 93% | 4.0 | 8, 22%, 3% | — |
| Water drunk | 54% | 39% | 5.7 | 27, 41%, 1% | 97% |
| Cow eaten | 56% | 34% | 1.6 | 80, 57%, 6% | **26%** (the cap hides the rest) |
| Zombie killed | 55% | 31% | 1.7 | 79, 58%, 7% | — |
| Arrow hit | 49% | 25% | 1.0 | 36, 39%, 13% | — |
| Skeleton killed | 32% | 18% | 0.7 | 61, 49%, 15% | — |
| Ripe plant eaten | 2% | 0% | 0.0 | — | 44% |

All 269 plants eaten were planted in the same life, a median 915 steps earlier (ripening takes 600). ε = 0.1 lives
see the rare consequences 2-3x more often (cows 95% / 79%, 4.3 per life).

## A. Persistent world (`persistent.py`, `run/persistent.json`; 128 worlds per ε, 5,000 steps)

**Correction (12-17, Codex, [`20261217_memory_design_review`](../20261217_memory_design_review/RESULTS.md)):** the
respawn in `laws.py` cleared the creatures' masks and occupancy but not their positions, health and cooldowns, and
Classic rebuilds every creature mask from health > 0 on each DO (`game_logic.do_action`), so old creatures came back
(after 95% of the random player's respawns, half of the ε = 0.1 player's). The dead body's cell also counted as
occupied in the spawn search. With all transient state reset and the body excluded, lives per 5,000-step world are
11.3 / 27.7 / 42.5 / 44.6 (not 12.7 / 34.4 / 69.3 / 136.9 below); for the ε = 0.1 player, 37.7% of later lives'
entering cells were last seen in another life and 30.4% more than 256 steps ago. The ε 0.25-1.0 columns below are
distorted, the ε = 0.1 column mildly. The shorter later lives are partly the terrain earlier lives changed: restoring
the initial terrain at the third respawn adds 64 steps [32, 97] and 4.3 achievements (Codex). The code is left as run.

| | ε 0.1 | 0.25 | 0.5 | 1.0 |
|---|---|---|---|---|
| Lives per world | 12.7 | 34.4 | 69.3 | 136.9 |
| Life length: first / second / later | 800 / 523 / 342 | 277 / 172 / 140 | 181 / 94 / 70 | 138 / 47 / 36 |
| First life, cells entering view: never seen / last seen > 256 steps ago | 40% / 8.0% | 51% / 0.9% | 51% / 0.2% | 55% / 0.0% |
| Later lives, entering cells last seen in an earlier life | 40% | 57% | 69% | 83% |
| ... of which more than 256 steps ago | 27% | 23% | 14% | 4% |
| Later lives' frames with a cell an earlier life changed in view (mean cells) | 64% (4.3) | 80% (5.1) | 89% (5.7) | 96% (5.6) |
| Deaths: zombie adjacent / lava / skeleton or arrow / needs at zero | 87 / 1.7 / 3.4 / 7.5% | 96 / 0.5 / 1.4 / 1.8% | 98.5% zombie | 99.6% zombie |
| Later lives that see an earlier death site | 80% | 94% | 98% | 100% |
| Death sites' distance from spawn (median) | 18 | 15 | 8 | 2 |

- Long-gap returns (last seen > 256 steps ago) rise from 8% of entering cells in the expert's first life to 30% in
  its later lives (27% last seen in an earlier life, 3% earlier in the same life); for the noisier players from 1% or
  less to 4-23%.
- Death sites are seen again mostly because lives start at the spawn and deaths cluster near it, and 87-99.6% of
  deaths are to zombies, which roam: in Classic a death site rarely carries a cause tied to the place.
- Later lives are shorter. Not explained by starting at night (expert's later lives by start light: day 364, night 351
  steps); partly the terrain earlier lives changed (see the correction above).

## B. Law ranges (`ranges.py`, `run/ranges.json`; 128 paired worlds per value, the expert, 2,500-step lives)

Standard laws: the expert lives 2,146 steps (23% die), 20.6 achievements; the anchor (ε = 0.1, standard laws) 633
steps, 17.6. **Every value tested passes the declared criterion**, which turned out loose: the anchor sits far below
the expert. The effects, as achievements / mean life (the standard: 20.6 / 2,146):

| Law | Range tested | Worst value (achievements / life) |
|---|---|---|
| Cow food (6) | 1-8 | 1: 20.3 / 1,577 |
| Water drink (1) | 1-4 | none worse |
| Plant food (4) | 1-8 | none worse |
| Hunger period (25) | 10-50 | 10: 20.4 / 1,829 |
| Thirst period (20) | 8-40 | 8: 19.7 / 1,742 |
| Fatigue period (30) | 10-60 | 10: 19.9 / 1,940 |
| Health recovery period (25) | 10-60 | none worse |
| Zombie damage awake (2) / asleep (7) | 1-5 / 3-9 | 5: 18.6 / 1,337; asleep 9: 20.4 / 2,071 |
| Zombie / skeleton cooldown (5 / 4) | 2-12 / 2-8 | none worse than 20.5 / 2,087 |
| Arrow damage (2) | 1-4 | 4: 20.4 / 2,034 |
| Ripening time (600) | 100-1,200 | none worse |
| Day length (300) | 100-1,200 | none worse |
| Zombie / cow / skeleton health (5 / 3 / 3) | 1-12 / 1-8 / 1-8 | zombie 12: 20.2 / 1,905 |
| Spawn chances: cow (0.1) | 0.02-0.2 | 0.02: 20.3 / 1,519 |
| zombie by day / night (0.02 / 0.1), skeleton (0.05) | x0.25-x4 | zombie by day 0.08: 20.0 / 2,054; by night 0.4: 20.3 / 1,965 |

**Joint draw** (256 worlds, each law uniform over its tested values, the same worlds under standard laws):

| Player | Life: varied laws / standard | Achievements: varied / standard |
|---|---|---|
| Expert | 1,185 / 2,219 (−1,034 [−1,179, −888]) | 18.2 / 20.7 (−2.4 [−2.9, −2.0]) |
| ε 0.1 | 474 / 655 (−181 [−275, −91]) | 15.4 / 17.6 |
| ε 0.25 | 255 / 284 (−29 [−62, +2]) | 11.8 / 13.5 |
| ε 0.5 | 179 / 174 (+5 [−13, +25]) | 7.7 / 8.3 |
| ε 1.0 | 130 / 140 (−10 [−21, +2]) | 2.0 / 2.2 |

The expert under varied laws still beats the anchor (1,185 > 633 steps, 18.2 > 17.6). The corpus a varied world would
yield changes little for the noisier players; the expert's own lives halve.
