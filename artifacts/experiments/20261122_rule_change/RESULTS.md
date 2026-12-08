# Does one observation of a changed rule change the world's next prediction? No

P1.5 checkpoint 10, frozen.
- **Episodes:** 150 DEV episodes with at least two drink events, replayed exactly under rule B (water gives +2 drink)
  and rule A.
- **Replay check:** the rule-A replay reproduces the stored frames to within 1 grey level.
- **Draws:** 8 native 4-step draws per drink event, read by S2's HUD reader.

| Group | Events | Reader floor | Drawn +2 | Drawn +1 | Unchanged | Other |
|---|---|---|---|---|---|---|
| A (trained rule) | 2,193 | 0.986 | 0.5% | 77.5% | 20.2% | 1.8% |
| B, first drink of the episode | 150 | 0.993 | 0.1% | 84.2% | 15.7% | 0.1% |
| B, a +2 seen within the last 8 frames | 532 | 0.848 | 1.5% | 77.3% | 16.4% | 4.7% |
| B, a +2 seen earlier in the episode | 573 | 0.901 | 0.2% | 67.3% | 31.0% | 1.6% |

**The reader floor is a reader weakness, not the rule change.**
- The reader reads a real 9 in the drink cell as a 3: 74 of 119 and 47 of 90 events in the two evidence groups, and
  28 of 65 under rule A.
- Rule B reaches 9 more often (7 + 2), so its floor is lower.
- Two evidence groups fall below the declared 0.95 floor. So, beyond the declared reading, the shares are recomputed
  on the events the reader reads correctly:

| Group (reader-correct events) | Events | Drawn +2 | Drawn +1 | Unchanged |
|---|---|---|---|---|
| A | 2,163 | 0.50% | 78.5% | 20.2% |
| B, first | 149 | 0.08% | 84.7% | 15.1% |
| B, recent evidence | 451 | 1.80% | 80.1% | 14.6% |
| B, older evidence | 516 | 0.17% | 68.9% | 29.9% |

By the number of earlier +2 drinks seen in the same episode (reader-correct B events):

| Earlier +2 observations | 0 | 1 | 2-3 | 4-7 | 8+ |
|---|---|---|---|---|---|
| Events | 149 | 138 | 204 | 230 | 395 |
| Drawn +2 | 0.08% | 0.27% | 1.84% | 0.98% | 0.66% |
| Drawn +1 | 84.7% | 76.9% | 81.8% | 73.6% | 69.6% |

## Reading

**By the declared reading, the fast channel doesn't adapt.**
- P(+2 | evidence) - P(+2 | first) is 0.014 (recent) and 0.001 (older), against a bar of 0.05.
- P(+2 | evidence) is at most 1.8%, against 0.10.
- After eight or more observations of the new rule in the same episode, the world still draws the trained +1 in 70%
  of draws and +2 in 0.7%.

**What this establishes:**
- The deployed world's memory (the record, the belief, the 8-frame context) carries what it saw, but its predictions
  don't revise from an observed rule change.
- We have memory, not adaptation. The world was trained on one rule set, so nothing ever asked it to infer rules from
  context. This is the measured form of "we already have both channels": the in-context channel isn't there.
- A side fact: under its own trained rule, the world leaves the drink digit unchanged in 20% of draws after a drink,
  the increment under-drawing seen before.

**What it doesn't establish:**
- whether in-context adaptation can be learnt, with training across rule variants as AdA and Nagabandi et al. do;
- how fast the weight channel absorbs the rule (proposed in saccade/design/AGENT.md).

**Limits:** one checkpoint, one rule change (a value change on a HUD digit), off-policy rule-B episodes. The reader's
weakness on 9 is reader-specific.

## Matched history and natural variation EDA

`evidence_eda.py` evaluates frozen P1.5 checkpoint 10. Each pair starts from an eight-frame prefix where the
alternative has starting drink one point lower. A recorded +1 or its alternative +2 gives the same final drink value
at the evidence event. From that event to the later query the images, actions, rewards and terminal flags are shared.
The pair also shares each of its eight denoising draws. The evaluation keeps one query per episode within each lag band
and admits query starting digits at most 5. The renderer atlas exactly matches the selected original drink patches.
Independent simulator replay of two cases per band reproduced the context pixels exactly and verified +1 versus +2
at the query. These are selected, truncated histories with a controlled prior change in one HUD field.

| Frames from evidence to query | Pairs | +2 after +1 history | +2 after +2 history | Drink-cell record-read RMS, median | Predicted-belief RMS, median |
|---|---:|---:|---:|---:|---:|
| 1–7 | 24 | 1.04% | 3.13% | 0.02794 | 0.05181 |
| 9–32 | 12 | 0% | 0% | 0.01261 | 0.02030 |
| 33–96 | 20 | 0.63% | 1.25% | 0.00617 | 0.00943 |

A renderer-codebook decoder read every selected real evidence and query digit correctly. It agreed with the S2 reader
on the +2 rates in all three bands. For 9–96, the eight recent periphery frames are token-identical between histories.
The drink-cell record, that cell's learned denoiser read, and the predicted belief still differ in every pair. These
differences establish sensitivity to the earlier observation. Semantic recovery of the earlier increment from those
tensors, a learned rule representation, and native fast adaptation remain open. Eight draws per episode and the
selected cases limit precision. Zero observed +2 draws in the middle band describes the sample.

The original labels cover 8,069 TRAIN episodes and 1,009 DEV episodes. All 41,530 positive drink changes in TRAIN and
all 4,689 in DEV are +1. Consecutive drink decrements with no intervening DO and an unchanged sleep state are exactly
21 frames apart awake (3,218 TRAIN, 396 DEV) and 41 frames asleep (146 TRAIN, 15 DEV). The corpus supplies variation
in transition outcomes tied to context, while this water yield stays fixed.

Run with `JAX_PLATFORMS=cpu MAMBA_DETERMINISTIC=1 .venv/bin/python -m artifacts.experiments.20261122_rule_change.evidence_eda --out artifacts/experiments/20261122_rule_change/evidence_eda.json`.
The JSON preserves selected episodes, frame indices, individual draws, calibration checks and the checkpoint SHA-256.

## How much evidence the native parameter variants provide

`variant_observability.py` audits candidate benchmarks on CPU. It fits a small pixel observer and leaves the Saccade
checkpoint and simulator source untouched. The goal is to compare evidence availability before selecting an
adaptation experiment.

### Day length

The installed renderer produced 768 scene–phase pairs for 300- versus 450-step days across 24 recorded DEV scenes.
Terrain and player state were fixed inside each fragment. The paired starts share phase, state,
and rendering keys, and their first frames are pixel-identical. Later rendered frames use the stock light equation
and independently drawn noise keys across time, shared within pairs. A quadratic ridge observer used map RGB means
and standard deviations at elapsed offsets 0, 1, 2, 4, 8, 16, 32 and 64 as available. Four folds hold out whole scenes.

| Elapsed frames | Held-out scene accuracy | Oracle with quantized light and the phase bank |
|---|---:|---:|
| 0 | 50.0% | 50.0% |
| 1 | 69.3% | 76.7% |
| 8 | 79.5% | 95.0% |
| 16 | 85.5% | 96.7% |
| 32 | 89.8% | 99.3% |

The scene-bootstrap interval at 8 frames is 75.3–83.1%. Both hypotheses share the starting lighting. With the same
starting phase, only 3 of 87 daylight phase anchors differ in whether night begins within 16 steps. This makes near
dusk the informative stratum for a short-horizon decision. Pixel classification measures sensory evidence under
controlled fixed scenes. Performance under moving scenes and native context-driven prediction remain open.

### Zombie spawn rate

On 304,898 DEV transitions, 13,872 zombie slots change from inactive to active. Of these, 260 are immediately in the
7×9 view. Every one of the 260 occurs on DO with positive health in the inactive slot on the previous frame. The
installed action code can reactivate those slots. Three exact replays (DEV episode/frame 1/37, 2/921 and 3/135)
confirmed that their masks turn on inside `do_action`, before the spawn logic, and reproduce the saved coordinates.
This is the previously documented [DO reactivation mechanism](../../../saccade/design/READING.md#flow-parsing-births-confounding-uncertainty-2026-10-25-evening).

Among 8,421 non-DO slot activations, zero start in view and zero start within nine Manhattan cells. Of these,
2,786 are seen before the slot next goes inactive, at a median delay of 10 frames among those seen. Slot activations
are a conservative instrument for fresh instances, since same-step slot reuse can evade the mask transition.

An optimistic equal-prior Bayesian observer sees every independent eligible spawn draw at a fixed light level.
It distinguishes the default rate from twice that rate with 56.5% accuracy at 8 daylight opportunities and 68.0%
at 8 fully dark opportunities. Reaching 80% takes 199 opportunities in daylight and 29 at full dark in this
calculation. The raw opportunity observer and the pixel scene probe measure different information conditions.
Spawn-rate inference from real image trajectories remains unmeasured.

Reproduce with `JAX_PLATFORMS=cpu .venv/bin/python -m artifacts.experiments.20261122_rule_change.variant_observability --out artifacts/experiments/20261122_rule_change/variant_observability.json`.

## Clock curriculum and replay coverage

`clock_curriculum_eda.py` counts an interval between two consecutive awake decrements at the stock spacing,
then separately counts a third decrement to use as a prediction target after that evidence. The main filter
excludes actions that might reset the relevant clock. It uses water-facing DO for thirst and DO facing a ripe
plant or cow for hunger. The latter also excludes unsuccessful cow attacks. A strictly no-DO screen is retained
in the JSON. These are clean sufficient cases. Other forms of evidence, including a missing expected tick,
remain possible.

| Clock | Episodes with clean interval of 1,009 DEV | Median completion of first interval | Episodes with third drop by step 128 |
|---|---:|---:|---:|
| Thirst | 930 | 42 | 477 |
| Hunger | 860 | 84 | 147 |
| Fatigue | 682 | 111 | 80 |

Given a clean stock-thirst triple and uniform alignment to the training boundary, the probability that the two
evidence events and the third target share one chunk is 32.8% for 64 frames and 83.2% for 256. This is a geometry
estimate. The forward state can carry evidence across a boundary even though gradients are truncated there.

The replay audit samples 96 DEV episodes, capped at 256 recorded steps per episode, with the same stock actions and
keys on both sides. It changes the two thirst threshold comparisons inside the simulator in memory, from `> 20`
to `> 14`, giving an effective awake period of 21 versus 15 steps. The stock replay reproduces the saved state
fields, rewards and terminal flags for all 18,204 steps. The shorter rule yields 96 clean intervals and 80 third
drops by step 128, against 84 and 46 for stock at that horizon. The shorter replay first terminates earlier in
31 of 96 episodes, retaining 17,693 frames. In 62 episodes at least one tracked field other than drink changes
within common support, with a median first difference at step 171.5 among affected episodes. Fields include player
health, food, energy, position, sleep, active zombie positions, reward and termination. Old action traces supply
legitimate world-model data under the changed simulator, with behavior and coverage inherited from the stock policy.

The snapshot shortcut screen splits by source episode. At shared steps 21–64, a table fitted from the current
drink digit alone identifies the regime at 66.4%. Adding elapsed episode age gives 81.8% over 8,210 observations.
Both are at chance before the earliest possible variant tick. The supplied age is an audit feature. This shows
why successful prediction on ordinary variant replays could be explained by a shortcut, and why a context-use
gate needs matched current evidence and independently varied clock phase.

Reproduce with `JAX_PLATFORMS=cpu .venv/bin/python -m artifacts.experiments.20261122_rule_change.clock_curriculum_eda --out artifacts/experiments/20261122_rule_change/clock_curriculum_eda.json`.
