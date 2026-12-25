# Joint memory fine-tune · plan

19 December 2026 · Claude, at the user's request ("write the plan with Codex's fine-token arm included") · Settings:
[config.yaml](config.yaml) · For review before any code or run.

## Why

Phase 3 ([results](../20261218_memory_in_belief/RESULTS.md)) fine-tuned Mamba and its read against a frozen world and
learned no use of memory. The [memory-demand study](../20261219_memory_demand/RESULTS.md) located why the test could not
pass: the frozen world applies Classic's yields even when the true yield sits in its own 8-frame context (2.9% correct,
Classic's rule 89.5%). AP1 world 1 was trained where no consequence ever depended on experience, and its consumers were
frozen. The design asks that memory's use emerge from need ("We give the agent capabilities and let need decide their
use"). That needs every consumer free to adapt, on the agreed experience, under AP1's own losses. Phase 2's world test
worked for the opposite reason: its consumer already used place reads.

This run tests memory use before the integrated AP1: AP1 world 1 continued on the persistent corpus with everything
trainable except perception, and nothing added to the objective. It also tests Codex's routing of place evidence to the
fine tokens ([Phase 4](../20261219_phase4/RESULTS.md), section 3) where the denoiser can adapt, which its frozen-system
result could not.

## What is trained

From AP1 world 1 (checkpoint 10), its AdamW moments continuing at its final rate:

- **Trainable:** Mamba with a fresh read (Phase 3's design, output projection at zero), the denoiser, the reward,
  continuation and forecast heads, the glimpse head and the pixel decoder.
- **Frozen:** perception (the inputs are archived tokens) and the eye (gaze follows the archived tape).
- **The world's place reader:** Phase 3's starting reader, trained on its own task (Phase 2's first-step prediction on the
  natural mix) as in Phase 3, now with AP1's context code. It runs forward only inside AP1's pass. The denoiser's side
  of the interface (the injection projection and gate) trains with the denoiser.
- **Losses:** AP1's own (`saccade.train.p1_losses` unchanged): frame prediction (G1), glimpse prediction (G2), reward and
  continuation (G3) and their forecasts (G4), with the harmoniser continuing. No memory objective, no new signal.
- **Data and length:** Phase 3's: 192 persistent training worlds (half with varied water, cow and plant yields), the same
  stream order, 1,800 updates (one pass, ~0.92M frames).

**Two arms, identical except one connection:**

| Arm | Place read reaches |
|---|---|
| Canonical | coarse and fine tokens directly (AP1's `Place.inject`) |
| Coarse only (Codex) | coarse tokens and lighting; zero at the 9 fine positions, so fine tokens get place evidence only by attending to the coarse ones (later frames' coarse tokens still read earlier glimpse tokens) |

Phase 3 (the frozen world, same data order) and AP1 world 1 are the references. They are already trained, not new arms.

## Preflight (before the run, committed with the code)

1. Canonical arm at update 0: AP1's losses and beliefs bit-identical with and without the read (deterministic algorithms).
2. Coarse-only arm at update 0, on a single frame with no earlier frames: the coarse and lighting outputs bit-identical
   to the canonical arm (physical tokens never read their own frame's glimpse tokens), the fine ones different. Over a
   chunk they can differ, because physical tokens read earlier frames' glimpse tokens (`denoiser.past_glimpses` is on in
   AP1 world 1). Codex's bit-identical coarse result came from single-frame predictions whose context had no place
   injection. The arm's update-0 difference on the held-out losses is reported as its starting point.
3. Gradients reach every trainable part. None reach perception, the unused World-T3 stores, or the world reader from
   AP1's losses.
4. The world reader's own task uses the context code (7/8 signal, step index 3).
5. Seconds per update and peak memory on the 6 GB card.

## Evaluation on the fresh worlds 216–311 (never trained on)

**1. Does memory get used?** (both arms) AP1's own losses on every chunk of every fresh world, with the read on, off and
causally shuffled (each query's legal entries rotated among themselves; Codex's control). Same loss noise for every
switch, arm and reference. Primary: the harmonised total; components reported. Whole-world bootstrap.

- **Claim:** with every consumer trainable, memory's use emerges under AP1's own losses.
- **Competing explanation:** any gain comes from continued training on these worlds, not from memory.
- **Separation:** the switches. On against causal shuffle separates using particular contents from any read at all;
  on against off adds the read's cost.

| Reading | What it means |
|---|---|
| On beats causal shuffle (95% interval below 0), and on − off within tolerance | Use emerged. Candidate for the integrated AP1 |
| On ≈ shuffle ≈ off | No use at this scale; read the diagnostics below |
| On worse than off beyond tolerance | The read costs; it fails the design's entry rule |

Tolerance: the upper 95% bound of (on − off) total loss at most +1% of AP1 world 1's held-out loss. This is a choice for
review, not from a source.

**2. Diagnostics, read, never trained towards** (both arms):

- **Yield use by where the evidence is** ([evidence.py](../20261219_memory_demand/evidence.py), AP1's code): same life by
  age, earlier life only, none.
  - Within-life accuracy rising above AP1's means the world learned experience-conditioned consequences.
  - On-off differences on earlier-life cases show whether the read carries the cross-life part.
  - No within-life learning means AP1's losses on this experience give too weak a signal at this scale (yields touch
    1 cell in 81, ~0.3% of frames). That is a finding about the experience, not about memory.
- **Where the read puts its weight by age** ([diagnose.py](../20261218_memory_in_belief/diagnose.py)): a delay line again,
  or further back.
- **Against Phase 3:** whether unfreezing avoids Phase 3's losses (cross-life counter −2.0 points, sleep-onset error up)
  on the standard references.

**3. Fine-token routing** (coarse only − canonical, paired by world and noise). Primary: the fine part of G1 and G2
(glimpse tokens and pixels). Guard: the coarse part of G1 within the same tolerance.

| Reading | What it means |
|---|---|
| Coarse only better on fine prediction, coarse guard holds | Codex's routing holds when the denoiser can adapt; the simpler connection wins |
| No difference | The frozen-system gain was an incompatibility joint training resolves; the simpler connection remains an option |
| Canonical better | The direct path carries useful evidence once its consumer is trained |

## Budget

About 2 hours of training per arm (Phase 3's ~3 s/update plus the denoiser's parameter gradients; measured in the
preflight). About 3 hours of evaluation: held-out losses (~16 min per switch per arm, plus the two references), the
yield test (~25 min per arm) and the age readings. About 7 hours in all, run one after the other.

## Limits

- One seed. 1,800 updates are 3.6% of AP1's frames, at AP1's final rate, so adaptation may be slow.
- Perception and the eye are frozen; gaze follows the tape.
- The world reader learns only through its own task.
- 8 streams instead of AP1's 16.
- Gains over AP1 world 1 can come from continued training; only the switches isolate memory.
- The tolerance is a choice.
- AW1's need (the corpus's player remembers 64–256 steps) is not tested here.
