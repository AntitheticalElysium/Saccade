# Recent context from the shared observation store

## Verdict

Direct projections from stored observations preserved archival recall on this panel, but left a material short-term prediction gap after the 120-update pilot. The observation store and the computation that contextualizes its latest entries are separate design choices. A common observation store can retain a derived recent view.

## Controlled pilot

The score-split world at update 2000 supplied the initial weights. The temporal masks and two temporal attention layers stayed active. Their previous-frame K/V source changed from the denoiser's contextualized hidden states to learned projections of the stored percept. The archive map reader, four-donor nomination and all non-denoiser modules stayed in place. The underlying place code, the frame score, and the spatial record and belief networks were frozen. The test compared checkpoints with matched inputs and noise. The native reference was the starting checkpoint. The replacement trained for 120 updates using the ordinary shortcut loss, 398.2 seconds including initialization. There was no matched extra training in the native reference because the candidate still missed native parity.

The DEV loss panel has 818 requests from 25 episodes, with fixed motion and archives. Changes below use the native reference. Episodes are the bootstrap unit.

| Denoising error | Cold replacement | After 120 updates |
|---|---:|---:|
| Full percept | +63.09% | +6.80% [6.04, 7.63] |
| Previous-view cells | +79.41% | +6.95% [6.28, 7.70] |
| Revisits shown somewhere in the past eight frames | +39.97% | +4.56% [−0.53, 10.07] |
| Longer revisits supported by a selected archive frame | +26.55% | +0.58% [−1.06, 2.40] |
| New map cells | +12.94% | +2.51% [−0.45, 5.53] |
| HUD | +25.07% | +9.58% [4.76, 15.03] |
| Glimpse | +46.46% | +7.49% [5.86, 9.65] |
| Lighting | +372.37% | +29.05% [22.25, 36.23] |

At signal level zero, the remaining full percept error was +8.48%. The new path recovered about 89% of its cold-start gap while leaving a significant residual. The full-percept residual was +8.57% at update 60 and +6.80% at update 120. Parity remains unresolved beyond this budget.

## Normal entry points and cost

- Perturbing the stored payload at the target time and later produced zero change at or before that target. Perturbing an eligible prior observation changed it. The native validity and same-episode temporal masks stayed active.
- FP32 batched predictions and streaming predictions with the projected recent view agreed to a maximum absolute difference of 1.7e-6 on the checked sequence. The first parity attempt inherited BF16 autocast and tripped the FP32 tolerance. The reported check explicitly disabled autocast.
- The one-stream context-write microbenchmark was 14.76 ms for a native write and 2.92 ms for a stored-percept projection. The projection avoids a context denoising pass. This benchmark covers the write only. The training pilot took about 3.20 seconds per update after warmup, without a matched full-update timing. Neither timing is a measured P1 saving.
- On the standard one-step panel, raw 17–64 revisit accuracy was 84.26% native and 84.72% projected (54 cells). Surprising first sightings were 33.79% and 32.29% (199 cells). The horizon bands beyond 64 steps have 21 cells each.
- In the 16-step self-fed comparison, the projected recent view and historical lookup both used the same observation entries. With recorded motion, shared starts and shared rendering noise, observed terrain differences were +1.52 points for short revisits, −4.09 for 17–64-step revisits, and +3.41 for older revisits. All three paired episode-bootstrap intervals include zero. These small panels cannot establish rollout equivalence, and they isolate recall from the sampled motion error by design.

The scripts preserve the existing historical reader. Fixed historical donor nomination is a control for this experiment. Neither routing all memories through one attention operation nor learning post-local historical selection was tested in this pilot.

## One-layer substitutions

On the same trained checkpoint and same DEV requests, each diagnostic restored native contextual keys at one layer in turn. Projecting only at layer 4 gave +5.58% full-percept error against the native checkpoint. Projecting only at layer 8 gave +4.21%. Both left substantial HUD and lighting gaps. These are frozen substitutions on a jointly adapted checkpoint. They give no evidence of a drop-in repair from restoring either layer alone, and leave hybrid retraining untested. Layer 8's native keys can carry a temporal update from layer 4, a path the direct per-observation exporter omits.

## Compatibility path

The native denoiser was run again with the dream's observation store supplying both the archival lookup and the recent observation that goes through the native context computation. Each imagined frame was written to the observation store before its recent view was materialized. The derived four-frame K/V view belongs to that dream's store. The real archive is read-only during the dream.

All per-episode revisit counts matched the native baseline, including the archive-empty control. Recorded-motion shift scores also matched. One predicted camera shift differed among 52 counterfactual `opposite/told_moved` cases, so the test establishes matched measured revisit counts and recorded-motion shift scores, without bitwise equivalence of complete rollouts.

This gives a path to a common observation store with the native recent computation intact. The size of the derived view remains bounded by the four recent frames per temporal layer. The historical read can later query the same observation ledger after local attention, as a separate test.

## Source and reproduction

- Initial checkpoint SHA-256 `813c97e631dab74ee0f094a0b0b9f261de203335e1eac9a9944cee2e9babb757`.
- Trained replacement SHA-256 `61684cb606c8b12e584cc483bcb3ef9655b9172def99ba39f9c355e274361ca4`.
- The study runs with `MAMBA_DETERMINISTIC=1 LOC_DEVICE=cuda JAX_PLATFORMS=cpu PYTHONPATH=$PWD` from the repository root. Run `pilot.py store --updates 120 --cap 480`, then `eval.py` in `audit`, `panel` or `dream` mode for `native` and `store`. For the trained arm, pass `--weights` with the saved checkpoint path. The `.npz` audit rows and episode-level dream counts feed the summary scripts.
