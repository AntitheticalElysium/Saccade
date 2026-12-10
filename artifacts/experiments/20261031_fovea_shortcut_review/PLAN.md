# Frozen-checkpoint investigation of fixation shortcuts

Declared before new checkpoint evaluations, 2026-10-31. Read-only with respect to the trained models and canonical
package. Original P1 world 1 and P1-F checkpoint 10; no training or proposed fix is part of this investigation.

## Questions and separating controls

1. **Does the next viewing choice alter predicted physical consequences?** Keep a complete real history, its belief,
   and action fixed; vary only the next fixation. Generate the entire next percept from independent noise with paired
   random draws. Compare the guided-rule window, another valid window containing the counter, and a map window not
   containing it. All outputs are generated for their actual requested location. No mismatched token/position pairs,
   target glimpse, or denoising loss on a partially visible successor is used. Craftax fixation has no simulator effect;
   the physical next-state marginal should be invariant to this externally selected viewing action.
2. **Does a cue override the action?** From the identical real prefix, evaluate the recorded DO action and a NOOP.
   Recompute the predicted belief consistently with the action; earlier observations and beliefs stay fixed.
   Recover simulator state and step both actions using the recorded environment key. Verify the recorded-action render
   exactly against its saved successor; use both simulator successors as the physical references. A guided-window
   gain under NOOP without the corresponding simulator gain would be a particularly clear failure. A negative result
   does not establish that no other shortcut exists.
3. **Does actual successor evidence get read?** For each branch, encode the real simulator successor at each valid
   requested fixation and evaluate the native reward head with that branch's predicted belief. This separates a
   readout/exposure problem from generation failure without fabricating conflicting visual tokens.

## Population, budget and instruments

- First 300 dev episodes, wood and drink DO-attempt contexts selected from inputs only (awake, faced tree/water,
  starting count <=8, prefix length >=8). Up to 96 contexts per kind, balanced between first-unit and increment
  where available, deterministic seed 2031; prioritize episode diversity. Actual simulator outcomes are measured,
  never used to select a visually successful generated sample.
- Both checkpoints; real prefixes encoded under guided and random gaze. Three next fixations: rule, another
  counter-covering crop, map centre (3,4). Four generated futures per context and condition, common random numbers.
- Primary: generated periphery counter value relative to the branch's simulator outcome, copy / +1 / other / unknown;
  native expected reward and reward>0.5 probability. Qualified checkpoint-specific readers from the earlier evaluation
  are reused, with their support mask reported. The now-legible P1-F pixel decoder supplies a secondary rendering
  check for generated glimpses. Frozen readers are never refitted to generated outputs.
- Native reward head on real successors: probability assigned to the actual reward bin and reward>0.5 probability.
- Paired differences with episode-bootstrap uncertainty; raw per-context/per-sample values and source identities
  saved. Report first units and increments separately, unknowns and bounds, and original P1 as a sensitivity control.

## Interpretation and limits

Large current-fixation effects on generated periphery outcomes establish non-invariance of this learned world to a
viewing action that has no physical effect. They do not alone identify whether training guidance, architecture,
optimization or a particular internal pathway caused that behavior. Valid alternative crops can themselves be
unfamiliar under deterministic guidance: that is the capability being tested, not proof that every fovea teaches
shortcuts. A learned fixation chooser can also induce a cue and restricted support; self-choice alone is not a fix.
The prospective chooser should be assessed for pre-outcome inputs, exploration/support and counterfactual viewing
consistency. User clarification during preparation: P1-F2 is not canonized or implemented; the concept is to fixate
where learning progress is greatest, move away as progress winds down, and use this as pre-training before value of
information in P2/P3. Conclusions about that proposed chooser remain conditional.

Smoke checks precede the full evaluation: replay/render identity, full-prefix belief replay fidelity, checkpoint/
reader identity, fixation geometry and action consistency. Any discrepancy is recorded and repaired before scientific
readings; no model repair, hyperparameter search or long training run is authorized by this protocol.
