# AP1-P, the Pac-Man demo world: the run's readings (12-04)

Readings only. Whether the world is good enough for the demo is a separate question, decided together. No dream has
been looked at yet.

## The run

- **Unit `saccade-ap1p-1203`:** started 12-03 at 23:06:25 and ended 12-04 at 09:39 (10 h 33 min, against the 10.8 h
  projected). `Result=success`, no restarts.
- **Length:** 12,802,048 frames over 7,813 updates; the recipe is as in PLAN.md.
- **Phases:** 64-step chunks to update 6,250 (50% of frames), then 256-step chunks.
- **Speed:** 2.9–3.2 s per update at 64 steps and about 12.0 s at 256 (the benchmark measured 3.10 and 11.77).
- **Memory:** the GPU peaked at 2.34 GiB.
- **Warnings:** the log's only one is Mamba's deterministic-mode notice. Every loss stayed finite.
- **Outputs:** `run/world/ckpt_01..10.pt` and `latest.pt` (not committed), plus `log.jsonl`, `train.log` and `starts`.

## The monitor at each checkpoint

The monitor scores the held-out monitor split (23 games, 2,000 fixed windows, fixed noise and fixations). G1 is the
flow term of G1 (the ramp-weighted x-space error on the target frame), averaged over the 8 signal levels.

| Checkpoint | Update | Frames | G1 | Change on the last | Periphery effective rank |
|---|---|---|---|---|---|
| 1 | 1,250 | 1.28 M | 0.00953 | | 4.23 |
| 2 | 2,500 | 2.56 M | 0.00450 | −53% | 6.02 |
| 3 | 3,750 | 3.84 M | 0.00301 | −33% | 6.51 |
| 4 | 5,000 | 5.12 M | 0.00234 | −22% | 6.70 |
| 5 | 6,250 | 6.40 M | 0.00182 | −22% | 6.71 |
| 6 | 6,563 | 7.68 M | 0.00170 | −6.6% | 6.70 |
| 7 | 6,875 | 8.96 M | 0.00161 | −5.5% | 6.68 |
| 8 | 7,188 | 10.24 M | 0.00153 | −4.6% | 6.65 |
| 9 | 7,500 | 11.52 M | 0.00150 | −1.9% | 6.66 |
| 10 | 7,813 | 12.80 M | 0.00148 | −1.7% | 6.66 |

**G1 by signal level** (τ = 0 is pure noise; the ramp weight 0.9τ + 0.1 shapes these):
- At the end, from τ = 0 to 0.875: 0.00044, 0.00092, 0.00135, 0.00170, 0.00196, 0.00206, 0.00192, 0.00148.
- From checkpoint 5 to 10, every level fell by 17–21%.

**G1 was still falling at the last checkpoint (−1.7%), at the cosine schedule's floor rate (1.0e-5).** The flattening
over the last 40% coincides with the rate's taper. These readings can't tell "learned what this data and model allow"
apart from "the step size ran out": the cosine follows the budget, so nothing here separates the two.

**The periphery's effective rank** (of 16 dimensions) rose to 6.7 by 40% of the frames and then held.

## Training losses (mean over each span)

| Updates | g1 | tsp | rec | reward | reward forecast | cont forecast |
|---|---|---|---|---|---|---|
| 1,250–2,500 | 0.00474 | 0.0462 | 0.0423 | 0.109 | 0.310 | 0.0015 |
| 2,500–3,750 | 0.00279 | 0.0248 | 0.0223 | 0.085 | 0.259 | 0.0035 |
| 3,750–5,000 | 0.00185 | 0.0169 | 0.0149 | 0.081 | 0.259 | 0.0016 |
| 5,000–6,250 | 0.00152 | 0.0140 | 0.0122 | 0.064 | 0.220 | 0.0018 |
| 6,250–7,000 (256 steps from 6,250) | 0.00123 | 0.0124 | 0.0107 | 0.058 | 0.208 | 0.0019 |
| 7,000–7,800 | 0.00110 | 0.0119 | 0.0101 | 0.046 | 0.184 | 0.0015 |

At the last logged update, the reward forecast's error grows with horizon from 0.042 (1 step) to 0.171 (8 steps).

## Not yet read

- Dreams: open-loop rollouts under recorded keys on DEV games, decoded next to the truth.
- Play under a person's keys.
- Events: deaths, ghosts eaten, fruit, level clears.
- No DEV or FINAL reading has been taken.
