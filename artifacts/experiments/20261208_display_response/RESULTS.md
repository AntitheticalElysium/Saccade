# Temporal display response on the frozen 5k world

The playable viewer uses the same 5k model, 100% learned eye, eight proposals and original command path. A causal reader takes the last eight periphery observations, per-actor confidence and offset estimates, and the selected observation’s preprojection features. The event and trajectory changes affect the local presentation. The world owns outcomes, rewards and termination.

## What changed

The old display could freeze the picture on two inconsistent phase observations. Two successive trackers could separately hold an older position. The revised path accepts a credible current player observation close to the last displayed position before applying the final continuity check. It retains the existing teleport guard. It limits unusually fast corrections on continuously visible ghost tracks to eight pixels, the 99th percentile of observed motion on the development recordings. A gap clears that smoothing history.

The recurrent phase reader uses appearance and the distribution of per-cell changes. Four interaction models share their weights across actor pairs. The first pair learned from ordinary sequences, the second from contact-enriched sequences. Each pair includes a corruption-trained variant. Three small independently initialized models estimate onset and three estimate continuing death on native generated inputs. During active play the reader averages the onset and continuing scores. Presentation requires an onset score of at least 0.70 and recent visible contact within 13 pixels on this or either of the two preceding frames. This corroboration can miss a collision when an actor is missing. The renderer can consequently disagree with the world, and contact alignment is partly by construction.

## Development comparisons

The original archive contains 74,148 TRAIN observations. We used 72 episodes for the initial fit, reserving 16 for calibration. The expanded set adds 8,377 20-frame TRAIN segments from the v4 corpus, including 4,308 centered on death and 1,197 on frightened captures. These windows can overlap. A separate set of 320 generated TRAIN starts supplied 1,915 frames for fitting the native event heads. They are labeled by the recorded continuation, which becomes a weaker proxy as a dream diverges. We used the pilot and development panels to choose the reader and the threshold.

| Raw phase reader on 155,907 factual DEV observations | Death starts within two frames of 510 | Active frames read as death |
|---|---:|---:|
| Previous single frame | 103 | 8,268 |
| Retrained single frame | 47 | 337 |
| Transition-weighted single frame | 155 | 13,658 |
| Two-frame differences | 432 | 3,530 |
| Eight-frame GRU | 480 | 1,652 |
| GRU with expanded data | 506 | 365 |

Even the expanded GRU missed all 24 immediate generated death observations on the pilot. The interaction models and native examples address that transfer failure. Direct onset-only weighting produced brief, false freezes. A separate association experiment assigned ghost detections jointly across identities. It lost localization accuracy. Three additional ghost heatmap models used one frame, three frames and three frames with artificial corruption. On the real ten-tape controls, all three added false ghost sightings and on generated tapes they raised short-gap returns from 139 to 144–147. We kept the existing actor detectors.

## Final timing checks

The extra v4 split retained six distinct games after parent exclusions. The larger confirmation used v2 DEV recordings with the frozen v4 model. Each sampled start received real history, then six self-fed steps. The earlier and updated display saw identical observations. The table counts starts, with 32 in each cohort. The time target is the recorded game transition. These checks measure how the display interprets the observation, and a diverging dream can legitimately differ from that reference.

| Additional v2 DEV starts | Previous | Temporal |
|---|---:|---:|
| Death shown on first frame | 1 | 14 |
| Death by the third frame | 13 | 19 |
| Death in the two frames before actual onset | 7 | 6 |
| Death within three frames on frightened captures | 16 | 1 |
| Death within three frames on ordinary active controls | 3 | 0 |
| READY within three frames at restart | 19 | 18 |

On the six additional v4 contacts, exact onset rose from 0 to 3, and detection by the third frame rose from 2 to 4. The small sample leaves considerable uncertainty. The display was already in death at some control starts. Counts refer to new transitions during the scored interval.

## Movement, gaps and latency

The ten fixed tapes supply 4,173 predicted steps plus ten initial observations. The factual control uses the same recorded time ranges. Six tapes were used for development. The other four were checked during selection, so the aggregate is descriptive.

| Factual movement and phase | Previous | Temporal |
|---|---:|---:|
| Movement matched the correct direction, of 2,789 | 2,419 | 2,600 |
| Frozen, missing or outside play while moving | 256 | 78 |
| Requested direction change matched, of 558 | 392 | 422 |
| Death starts within two frames, of 12 | 3 | 10 |
| Death starts outside that tolerance | 41 | 2 |
| Named ghost positions within eight pixels | 7,117 | 7,115 |

The direction-change control scores a turn or reversal on the recorded frame when the recorded key agrees with the real displacement. It tests readout timing. The sealed world steering result is a separate test.

On the 1,848 steps both versions classified as active, player absences fell from 180 to 93 and moving transitions rose from 1,027 to 1,164. Named ghost absences changed from 1,730 to 1,739 across four slots per frame. Visibility switches fell from 562 to 519. Ghost displacements greater than ten pixels dropped from 254 to zero under the new bound. The bound limits visible correction speed, so this result alone says little about true localization. Both viewers had zero consecutive active jumps above 16 pixels.

The updated display showed 3,371 active observations versus 2,034 earlier. Across all ten tapes, including the extra active time, short-gap returns greater than 16 pixels rose from 30 to 43 for the player and 101 to 139 for ghosts. On intervals fully active in both views they fell from 23 to 17 and 72 to 60, respectively. Of the remaining 139 ghost returns only nine had even a weak spatial alternative near the previous location and 94 had both readers supporting the distant location. The same problem affected 38 of 43 player returns. Long gaps and wrong identities are still possible.

The final streaming implementation matched offline phase decisions at the checked sites within 0.000001 in probability. All 12 scripted commands reached SDL at 100% learned gaze. Median input-to-presentation time was 228 ms, p95 274 ms. This measures the event loop up through SDL. The improvement is in displayed movement and event interpretation.

[Native timing checks](run/external/final.json) · [Additional v4 cases](run/verify/final.json) · [Ten paired tapes](run/long_results.json) · [Keyboard](run/keyboard.json) · [Reader ablations](run/real_report.json)

## Reproducing the comparison

The experiment uses the 5k display bundle, the original archive, and the ten saved frozen-world tapes from the previous continuity audit. Run the following from the repository root. The sample collection and feature extraction steps need CUDA. The release package is bound to the checkpoint, primary reader and hidden phase reader by digest. The [viewer command](../20261207_ap1p4_demo/README.md) loads it at 100% learned gaze.

~~~bash
export OMP_NUM_THREADS=2 JAX_PLATFORMS=cpu MAMBA_DETERMINISTIC=1
module=artifacts.experiments.20261208_display_response
for split in pilot train holdout verify external; do
  .venv/bin/python -m "$module.samples" --set "$split"
done
for step in cache phase features interaction dense expanded native timing online confirm summary gaps; do
  .venv/bin/python -m "$module.$step"
done
~~~
