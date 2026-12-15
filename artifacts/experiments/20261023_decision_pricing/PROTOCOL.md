# Decision pricing pilot — PROTOCOL (2026-10-23, written before any run)

**Question.** What is a world-model property worth to the agent that will use it? Measured by
substituting the true simulator for the world model and corrupting exactly one property inside
the actor's imagined branches. Dependent variable: real-environment achievements, actor minus
its own frozen BC, on the 512 paired DEV seeds (30000+) at the native 10k cap.

**Why this property first.** The October world-model program (IC/PI/PI_ENTER, sleep onset,
pursuit, zombie adjacency, damage hedging) is mostly about keeping threats in imagination. The
extreme corruption, *threats never exist in imagination*, bounds the value of all of it for
this actor recipe.

**Stack.** Historical code at commit 84524c55 in a separate worktree (current d4mj no longer
evaluates these checkpoints: "world recipe differs from bundle recipe"). Checkpoints exactly as
the 09-03 oracle: encoder `eda/capacity6k/n64d16_s1/encoder_006000.pt` (+ training report),
world/heads/BC `eda/v2_phase2_attention/phase2_final.pt` (sha 409e11b5...). Reproduction check
passed: BC episodes on seeds 30000-30003 equal the stored 09-03 rows (steps, reward,
achievements).

**Script.** `run_oracle_pricing.py` = `run_oracle_phase3.py`@84524c55 plus `--corrupt` and
`--rng-offset`. `threat_free`: before and after every imagined step, zombie/skeleton/arrow masks
and health are zeroed, `mob_map` is rebuilt from active cows, and the frame is re-rendered from
the stripped state. Starting-context streams (BC) and evaluation are uncorrupted. Unit checks:
re-rendering an unstripped state reproduces the stored frame exactly; a visible zombie removes
25 sprite pixels; after a corrupted step no threat is active and cows are intact.

**Arms** (h=16, 2,500 actor updates, batch 16, as 09-03):
- clean s1 = the stored 09-03 run `oracle_horizon_h16` (+1.551 [1.258, 1.850]).
- clean s2: `--train-seed-base 21000 --rng-offset 7919` (actor-seed replicate).
- threat s1: `--corrupt threat_free` (seeds as clean s1).
- threat s2: `--corrupt threat_free --train-seed-base 21000 --rng-offset 7919`.

**Pre-declared readings** (improvement = actor − own BC, achievements; Δ = threat − clean, same seed):
- *No measurable value:* Δ ≥ −0.3 at both seeds.
- *Priced:* Δ ≤ −0.5 at both seeds, with the paired actor-vs-actor interval (same eval seeds)
  excluding 0 at both. Report the price as the mean Δ.
- *Anything else:* reported as is; seed variance is read from clean s1 vs clean s2.
Also reported, not used for the reading: episode length / death-time vs the day-night cycle,
per-achievement deltas (defeat_zombie, wake_up, crafting chain), imagined vs real reward.

**Limits.** One actor recipe (PMPO + BC prior, Direct MAE encoder, h16, 2.5k updates); a weak BC
that dies in every episode (median 195 steps). The price is for THIS recipe; a recipe that cannot
learn survival may not value threat fidelity even if a better one would.
