# Memory in the belief · plan

18 December 2026 · Claude, at the user's request (build and launch; one run, no control arms) · Design: EYE_AND_MEMORY.md
Phase 3, decisions of 12-18 in chat · Settings: [config.yaml](config.yaml) · Preflight: [preflight.json](preflight.json)

Written before the run. The question is whether the components learn to use the shared experience: does Mamba
learn to read it, and does the world's reader, trained on every frame, stop overwriting frames it should leave alone?

## What is trained

AP1 world 1 (checkpoint 10) is frozen except:
- **Mamba, the whole belief module** (percept and record projections, six mixers, the belief-to-world projection),
  continuing AP1's AdamW moments at its final rate 1e-5.
- **Mamba's new read**, one block before mixer 4 of 6. It forms its request at each percept token from
  [state before mixer 4, percept token]. Keys come from each transition's two sensory embeddings (no record) and its
  action. Values come from the transition's raw evidence: both observations' periphery, glimpse, glimpse window and
  lighting, plus the action, reward and termination. Two softmax heads with an empty answer, two stick-breaking heads.
  Readable: transitions completed by t − 5, and all of earlier lives. *Amended at the relaunch (e6f7b77b):* the first
  run gated the read by tanh(alpha), alpha = 0, and the gate never opened (about 1e-4 for 1,300 updates, run stopped,
  files in run/gated/). The relaunch has no gate; the read's output projection starts at zero (LoRA, ControlNet).
- **The world's learned place reader** (Phase 2's no-belief mixed reader, its moments continued). It serves every frame
  of AP1's chunked pass, forward only. It trains on its own task, Phase 2's first step from pure noise, on frames drawn
  from all usable frames (8 with live context, 4 cold), every periphery cell scored. The context beliefs come from the
  live Mamba, detached.

**Losses: AP1's own, unchanged** (saccade.train.p1_losses runs as is), for G1 frame prediction (shortcut forcing),
G2 glimpse prediction, G3 reward and continuation, and G4 their forecasts. The harmoniser continues. Nothing else is
added: no recall objective, no rehearsal, no new signal.

**Data.** Persistent Classic worlds 0–95 and 120–215 (192 worlds, about 0.96M frames). Each of 8 streams walks one
world from its start in 64-frame chunks after an 8-frame prefix. The tokens are the archived ones; G2's crops are
re-rendered from the original action tapes. Every frame's position and sleep flag match the archive. The frozen
encoders reproduce the archived periphery tokens exactly, and the glimpse tokens to within bf16 rounding. 1,800
updates, about one pass.

## Preflight (passes)

- Gate at zero: AP1's losses and beliefs bit-identical with and without the store (deterministic algorithms).
- The chunked world read equals Phase 2's single-frame code (relative 2.2e-7, fp32 summation order).
- Transitions too new for a query change nothing up to it, and do change later frames.
- With the output projection at zero only the projection gets a gradient. Once it moves, every read parameter does.
  No frozen part gets one. (Re-run for the relaunch; the first run's check was the same at gate zero.)
- Rewards are aligned as in AP1: the rewarded frames score about 0 nats at shift 0 and 15–25 at ±1.

## Evaluation, fresh worlds 216–311 (never trained on)

Within-model switches on the trained weights; no separate arms (the user's decision).

1. **Does Mamba use its read?** Beliefs recomputed with the read on and off. For each, the world's predictions on
   Phase 2's panels (changes, stable, obstructed, ordinary frames) and on Codex's sleep-onset panel. *Added at the relaunch (Codex):* memory shuffled, every stored
   entry's content moved to another entry, addresses and timing kept.
2. **Does memory carry a fact across lives?** Codex's 752 strict cross-life cases: a resource yield that an earlier
   life revealed and the current life has not. Score the predicted food or drink counter after the interaction,
   decoded by Codex's nearest-example readout.
   - Switches: read on; read off; the informative earlier transition forced into the read at the interaction; reads
     denied from 8 steps before the interaction (retention).
   - AP1 world 1's beliefs are the reference.
3. **Does the world's reader leave frames alone?** Sleep onsets and ordinary frames: Phase 2's reader as it was against
   the fine-tuned reader, and the empty read.
4. **Use:** the projection's size and the residual it adds (the gate, before the relaunch), attention mass on earlier lives, the empty answer, and how often a prediction changes when the
   read is switched off.

## What the outcomes mean

- **Read off worsens predictions and the cross-life counter improves with the read:** Mamba learned to use its
  experience under AP1's own losses.
- **Forced informative transition helps but the learned read does not:** the evidence is usable; finding it is not learned.
- **Neither helps:** this recipe, at this length, gives no signal. The projection's growth and residual tell whether the path opened.
- **Sleep-onset error falls to near the empty read while revision holds:** training on every frame fixed the world reader.

## Limits

- One run, one seed, no control arm. A gain over AP1 world 1 can come partly from continued training on these worlds.
  The switches show use, not the recipe's advantage.
- The eye, perception, denoiser and heads are frozen; gaze follows the archived tape.
- The world's reader is forward-only in the chunked pass, so it adapts only through its own task.
- 8 streams instead of AP1's 16.
- No policy, dream or eye use is tested.
