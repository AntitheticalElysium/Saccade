# Paired hostile-content transmission through Mamba

Authorized 2026-11-06. Written before collecting world-model outputs. Frozen F3
checkpoint10, selected before this bank; no world training or new architecture.
Question: can inspected hostile content cross Mamba, and does the native world
use that route for future harm? Accessibility and native use are separate.

## Source bank (250 independent dev episodes)

Use the first qualifying state in each episode, in dev-label order, until250.
Eligibility: t>=8, a nonterminal source with an outgoing action, awake, light>=.8,
actual health1 or2, and an adjacent grass/path/sand tile. Choose the adjacent
direction in an episode-index-rotated fixed order, never using model outputs.
Replay the full recorded history and require exact current-frame pixel equality.

On that real background construct three simulator states: remove all mobs and
arrows (empty); add one ready, health5 zombie in slot0 on the selected adjacent
tile; or add one health3 cow there. Rebuild occupancy. All other state fields,
including health, light, terrain, inventory and history, are identical. This is
synthetic evidence on real backgrounds; it is NOT a naturally occurring fine-only
bank. Preserve all original metadata and edits. Render through Craftax itself.
Verify all three NOOP futures on8 fresh common environment keys, saving reward,
termination, health, and pixels. Report all verification results, not a
model-selected subset. A ready adjacent zombie should cause2 damage; readiness
is hidden from the model, so oracle certainty is not its required forecast.

## Four-way input intervention

Current fixation is [3,4], containing the player and every adjacent tile. Encode
empty/zombie/cow renders. Use the empty frame's lighting latent for all composed
percepts, and explicitly report the original lighting difference. For each
animal build: both visible (animal p/g), fine only (empty p, animal g), coarse
only (animal p, empty g). Empty p/g is the shared neither-visible reference.
The composed p of an animal retains its original encoder FiLM computation;
swaps deliberately intervene at the percept interface, not the raw retina.
Within each fine-only contrast p/v/fix/reward/action/history are bitwise equal.
Cow controls distinguish hostile identity from generic object insertion.

Run each through the same full-prefix carry, then the same NOOP action. Read
the actual after-action belief and projected memory tokens; the current percept
embedding is NOT the Mamba transmission readout. Save raw fine tokens as the
acquisition reference. Full-prefix repeat, identical-input sham, and equality of
all held-fixed inputs are mandatory smoke checks. No gradients or weight updates.

## Accessibility readout

Seed961106 partitions250 episodes into200 fitting and50 held-out backgrounds.
All scene variants stay together. For each route (both/fine/coarse), fit readers
on empty/cow/zombie, with equal class frequency. Inputs: raw fine tokens or
after-action memory. Labels: explicit object identity, not an inferred feeling.
Standardise on fitting data only. Two fixed reader families: logistic regression
(C=1,max_iter=1000) and64-hidden GELU MLP (AdamW lr.003, decay.001,1000 full-batch
updates; seeds3/7). No hyperparameter search or test-selected checkpoint.
Control task: independently permute the three labels within each background,
identically for all features/routes. Report held-out3-class accuracy, zombie
AUROC and zombie-vs-cow discrimination. Pair/episode bootstrap intervals.
A failed finite reader is an accessibility null, not an information-erasure proof.

## Native future use

Same full history, action NOOP, future query fixation[7,1].16 sampler steps,
16 independent future draws with common random numbers across input conditions.
Commit the EMPTY current percept into one shared full denoiser cache, under its
pre-observation prior, and hold ALL cached keys/values fixed. Only Mamba's
after-action belief/memory changes between empty/both/fine/coarse. This blocks
fine-cache -> generated-glimpse -> outcome-head bypasses of Mamba.
Generate all250 scenes, four zombie conditions plus the fine-only cow control.
Also generate a declared natural both-visible reference with its own consistent
current zombie cache; this checks whether full visual conditioning can express
the danger, distinct from a memory-only route failure. It is NOT the isolated
Mamba contrast.

Native heads consume after-action belief plus the GENERATED future percept.
Report expected reward, probability of negative reward (<-.05), and death
probability. Marginalize continuation exactly over the256 categorical reward
bins, avoiding reward-sampling noise. Creature presence through F3's own frozen
reader is supplementary, not the sole danger readout. Preserve raw generated
latents and per-draw head scores. Also read simulator successors with the same
native head/instrument, explicitly marked real-outcome calibration.

## Interpretation / stop rules

All comparisons are within the SAME250 backgrounds. Show all-condition means
and paired scene-bootstrap contrasts (2000 resamples,seed961107). Primary native
contrast: fine-only zombie minus empty; both-memory and natural-both are capability
controls, fine-only cow is a specificity control. Report effects even if controls
fail. A both-control failure prevents attributing a fine null uniquely to fusion.
Positive memory probe + null native effect separates accessible content from use;
positive fine-only native harm response demonstrates this bounded Mamba route.
An OOD disagreement null cannot establish natural fine-evidence rejection.
This tests one observation followed by one action, not long-term retention.

Pin code/plan/checkpoint/reader/bank and imported shared implementation. Smoke
before full inference; stop on an invariant failure and preserve logs. No source
selection by head/probe outputs, scientific tuning, repairs or automatic followups.
