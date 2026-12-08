# AP1-P4 at 3,000 fine-tune updates

The latest saved model at the start of this investigation was checkpoint 31, absolute update 10,813, with checkpoint digest 9b8c9b4f0dd668bdc27838d50135b736a66b9f98a21a3855da3a5e38e572b1cf. The training trace records 500 more updates at 20% eyes with served head 501 since the 2,500 save. The attempt to publish the new 40% head failed both terminal cohorts. The common G1 monitor improved from 0.001827109 to 0.001798784. Every new test in this directory uses a frozen checkpoint on CPU.

## Native comparisons

Both checkpoints completed the same seven recorded action tapes with the same prefixes and sampler seeds, a 150-frame long run and six 16-frame runs. Each checkpoint uses its own lightweight reader, fitted on TRAIN. The factual checks are comparable across checkpoints. The 3,000-update reader places Pac-Man within 8 pixels on 333/345 factual visible frames and ghosts on 1,034/1,056. Phase accuracy is 89.3%. The frozen worlds use native v4 record writes.

| Reading | 2,500 uniform | 3,000 uniform | 2,500 published 20% | 3,000 published 20% |
|---|---:|---:|---:|---:|
| Pac-Man missing / 196 | 33 | 64 | 22 | 36 |
| Pac-Man within 8 px / 196 | 42 | 43 | 45 | 50 |
| Named ghost missing / 306 | 91 | 198 | 57 | 166 |
| Non-play on a real active frame / 213 | 15 | 84 | 72 | 66 |
| Named ghost appearance/disappearance switches | 157 | 112 | 99 | 114 |

The shorter tapes account for 11 additional missed ghosts under uniform and 13 more at 20%. Most losses therefore come from the long run, and the short runs regress as well. Absence can lower visibility-switch counts. On the same 32 sealed junctions and two draws, both first commands were correct on 34/64 at 2,500 and 31/64 at 3,000, paired −4.7 percentage points with 95% interval [−18.8, +9.4]. The two factual steering floors are equal at 26/32. The native READY first-frame reading drops from 5/12 to 3/12 on the same matched roots. The factual floor is 12/12 at each checkpoint. Resume rises from 4/12 to 6/12. These are small lifecycle samples.

[Steering](run/step3000/steering.json) · [Lifecycle](run/step3000/lifecycle.json) · [Uniform tapes](run/step3000/uniform-scores.json) · [Published-eye tapes](run/step3000/eye20-scores.json)

## Guidance on the existing null-action branch

CAER already fits the denoiser with the action dropped on 10% of training streams. The inference patch amplifies the difference between its current-action and its null-action coarse estimates by 1.5, with identical noise, prefixes and keys on both arms. It does not change the learned weights. Only coarse predictions are guided. The foveal cascade and the normal context commit operate on the resulting coarse prediction.

- Turn and straight both correct rise from 31/64 to 43/64, paired +18.75 points [+7.81, +31.25]. The quick coarse evaluator is exact with the full native sampler on its first batch in both arms.
- Correct reversal rises from 21/66 to 39/66, paired +27.27 points [+16.67, +37.88]. Correct release remains 46/62.
- On the seven self-fed runs with the published 20% eye, Pac-Man within 8 px improves from 50/196 to 82/196 and misses improve from 36 to 10. Named ghost misses rise from 166 to 188 and non-play calls from 66 to 101. The same trade-off occurs under uniform acquisition.
- Applying the same strength on the first two coarse denoiser calls gives 38/64 both-command successes, paired +10.94 points [+4.69, +18.75]. On the same seven 20% replays this yields 80/196 Pac-Man positions within 8 px, 223/306 named ghost misses and 94/213 non-play calls. It is also unsuitable as the default. The two timing schedules were tested only at this strength and one checkpoint.

[Guidance test](run/step3000/action-guidance.json) · [Early guidance](run/step3000/action-guidance-first2.json) · [Held keys](run/step3000/guidance-held.json) · [Guided replay scores](run/step3000-guide15/eye20-scores.json) · [Side-by-side playback](run/step3000/guide-side-by-side.mp4)

## What the display can recover

The current state renderer only reads coarse tokens. A shared-capacity cell probe finds that actual generated sharp tokens help identify Pac-Man in the chosen crop. In the 100-frame native one-step tape, average precision rises from 0.332 to 0.549 on 16 positive Pac-Man cells. This shows information left unused by a coarse display.

A second test batches nine display-only 3×3 crops and reuses the native physical keys. It leaves the world's actual sample and crop alone. Its centre tile matches the native fine sample in each tested world, to 2e-6. The batched queries cost 97–115 ms per native frame on CPU in two tests. The small model's full-board Pac-Man AP rises from 0.277 to 0.697. The checkpoint's existing whole-frame player tracker scores 0.824 on the same tape, and a simple foveal evidence correction scores 0.811. Sharp tokens carry usable evidence. This first fusion does not surpass the current full-frame tracker's accuracy.

Pellet flicker has a display component. Even real inputs produce 891 reappearances in the raw readout on the reference tape. A four-frame learned pellet reader cuts that to 453 and improves both aggregate counts of missed and false sites. It also leaves eaten pellets visible longer. Of 61 disappearances established by directly visible observations, the first visible absent state is read correctly in 12 cases versus 24 for the original reader. The present fit removes flicker partly by delaying real updates.

[Foveal crop audit](run/step3000/foveal.json) · [Whole-board comparison and costs](run/step3000/full-fovea-tracker.json) · [Pellet transition guard](run/step3000/pellets.json)
