# Predictive credit for the learned frame retriever

The experiment retains the original FrameScore architecture. The retriever has separate parameters from the score inside the read. The retriever learns from counterfactual prediction losses with the reader, its score, and the denoiser frozen. Geometry coverage supervision is confined to separate controls.

## Replacement credit on held-out episodes

On 4,906 natural-play requests, the split-run world scored five possible fourth donors. Three donors and the entire context stayed fixed. Comparisons shared two noise draws, at signal zero and a quarter of maximum. Alternatives came from the existing scorer, overlap, appearance, uniform sampling and age. The training target was prediction error on the recorded periphery, averaged over the two draws and all periphery tokens.

The learned FrameScore starts from the split checkpoint, fits on 4,532 requests, and evaluates on 374 requests from 10 episodes excluded from fitting.

| Fourth slot selection | Mean error | Delta from original | Paired episode interval |
|---|---:|---:|---|
| Original shared score | 0.0096125 | 0 | — |
| Prediction-trained FrameScore | 0.0092552 | −0.0003573 (−3.72%) | [−0.0005713, −0.0000765] |
| Geometry-ranking control | 0.0092512 | −0.0003613 (−3.76%) | [−0.0005857, −0.0000688] |

The interval resamples held-out replay episodes. Geometry and predictive credit have nearly the same mean on this candidate bank. This is a fourth-slot check conditional on three fixed donors.

## Native rendering panel

The same 16 DEV episodes and 12 starts per episode are matched at the frozen decoder and reader, with the same four-frame budget and noise. Rows report surprising revisit-minus-first-sighting agreement. First sightings are surprising, followed by predictable.

| Fetch score | Place reachable | 2–16 | 17–64 | 65–256 | 257+ | First sightings |
|---|---:|---:|---:|---:|---:|---:|
| Shared score | .724 | +.500 | +.321 | +.083 | −.049 | .323 / .821 |
| Learned coverage control | .980 | +.489 | +.411 | +.354 | +.338 | .337 / .823 |
| Prediction-trained score on all four | .980 | +.524 | +.462 | +.393 | +.355 | .323 / .823 |
| Prediction-trained fourth slot, three old ranks held | .689 | +.472 | +.311 | +.082 | −.073 | .324 / .821 |

Using the prediction-trained score for all four recovers much of the long-gap signal. A fourth-slot-only rescue does not reproduce the rendering gain, despite lower conditional replay prediction loss. The replacement objective and rendering judge probe different things, and both panels are small. The 17–64 point estimate remains below the previous .469 bar of the full protocol. The two learned selectors have the same coverage at this precision. Actual surprising revisit agreement at 17–64 is .824 for predictive credit and .778 for the coverage-trained control (54 cells). They also chose different fourth-slot candidates on 191 of 374 replay requests.

The geometry controls confirm that usable cues are present. A separate head trained on relative displacements decoded from the learned location code reaches .955 overall and .951 at 65+ on 72 DEV episodes, with the direct overlap-count input features withheld. The main result uses predictive credit with the original architecture and feature set.

## Integration

FrameMemory.fetch uses an independent scorer from parts["selector"] when provided. The read uses its own mem_score. This path matched the pilot's explicit scorer substitution bit for bit on all fields across 149 cached queries. The rendering comparison used the equivalent substitution in the experimental harness. P1 optimizer integration, refreshed utility labels after the reader changes, and full-panel validation are open.
