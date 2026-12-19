# What should survive an encounter?

The test concerns the public state that can go into an encounter. It says little about what a high-capacity decoder could reconstruct from all internal recurrent states with arbitrary conditioning.

## What is stored today

The [design](../../../saccade/design/EYE_AND_MEMORY.md) gives the belief at encoding a role in addressing. There are three relevant implementations.

* [AP1](../../../saccade/model.py) emits a corrected belief after processing the sensory and outcome token, then a prediction for the following observation after the action token. The spatial stores write projected denoiser activations. Belief can influence those values indirectly. There is no dedicated vector of residuals.
* The [request-context reader](../20261218_request_context/request_heads.py) can include the earlier **prior** in a key. The [Phase 3 reader](../20261218_memory_in_belief/memory_model.py) instead uses paired percept embeddings and action as keys. Its values include paired observations and outcomes. This preserves evidence from which differences can be computed. The historical posterior is absent from that value.
* In this pilot the new common cue uses the pre-observation belief. That vector has to exist at prediction time. The corrected belief is available after observation. We keep it for auditing. A result graded on the corrected state is therefore generous with respect to the added address.

In filtering language, an innovation is the observation minus the observation forecast. A state correction can be a transformation of this difference. In a linear Kalman filter the gain multiplies the innovation, so a direction suppressed by the gain can disappear from the update. Saccade has no constraint making the action token and corrected sensory token estimates in the same coordinates. We even allowed a fitted mapping between them. See the [Berkeley filtering notes](https://www-inst.eecs.berkeley.edu/~ee126/sp22/notes/kalman2.pdf#page=5).

## Evidence at the source

Replay AP1 world 1 from resets. Use the [prior audit's cases](../20261219_belief_audit/RESULTS.md), 17,346 ordinary interactions across 192 TRAIN worlds for fitting probes. Of 96 separate test worlds, 48 contribute the 752 strict earlier-life references. They point to 593 distinct sources. Of those 752 questions, 508 have a later answer different from the standard law. The source transition and the relevant counter are supplied for diagnosis. No source, target, event type or simulator value enters the moving agent in this experiment.

The [forecast](evidence.py) uses the learned denoiser's first estimate at zero signal on the four-step sampler ladder, with the measured position, predicted belief, S4D record and an eight-frame temporal window. The denoiser sees a random sample at the current position. It has no long-range place read in this diagnostic. Changing the current target in the context stream left tested predictions bit-identical. This is a stochastic, model-based estimate. It is not an exact conditional mean. The squared error was 0.01372 versus 0.07963 for copying the last view on 4,800 ordinary test transitions, and 0.01778 versus 0.03340 on the source events.

| Input to the same diagnostic | Two readings then subtract | Predict amount directly |
|---|---:|---:|
| Event type alone | — | 24.7% |
| Original stored prior | 18.2% | — |
| Replayed prior | 18.2% | 25.5% |
| Corrected state | 19.5% | 24.7% |
| Corrected minus predicted state | 20.4% | 25.9% |
| Both consecutive corrected states | 21.9% | 24.6% |
| 256 channels of sensory forecast residual | 83.7% | 83.7% |
| 256 channels of screen difference | 95.5% | 90.2% |

The two columns answer different questions. The first uses the earlier food-versus-drink decoder predicting the readings on each side. The second fits directly per interaction type. Both average the two nonlinear fits. Inputs are standardized from TRAIN, and the same seeded random projection compresses both sensory differences. See [original](belief.json) and [direct](direct.json). The forecast residual reduced accuracy against screen difference by 11.8 points [8.8, 14.7] on the first test. Only 128 residual channels paired with 128 posterior channels gave 80.9%. Adding the residual to the two posteriors gained 66.6 points [60.9, 71.9]. On distinct sources the prior to posterior improvement was small and positive, 18.6% to 21.8%, +3.2 [0.3, 6.1]. The correct conclusion allows for some information in belief. On conflicts the corrected state got 11.5%, forecast residual 84.1% and screen difference 95.2%.

**The information begins to become hard to access before recurrence.** With AP1's actual periphery input weights, direct decoding from a projected periphery difference got 88.7%. With the full sensory embedding including the different gaze locations and light, differencing the embeddings scored 75.6%. Asking the same probe to learn it from both embeddings got 27.8%. Even both random-projected peripheries side by side gave only 31.3%. The arithmetic is expressible by a linear value layer. It is difficult to learn that arithmetic in this data regime. The 75.6% measurement precedes S4D, outcome addition, recurrence and final normalization. Those steps are not individually identified by this comparison. [Projection controls](projection.json)

A ridge predictor of the corrected state using the prior explained 71.5% of held-out state variance. Decoding increments from the remainder gave 24.4%. Predicting from the last corrected state instead explained 80.4%, with 25.4% on the increment. [Cross-coordinate check](expected.json)

## Surprise and its contents

With no inventory labels, fit regularized linear and nonlinear probes to the signed 1,296-channel difference and separately to its RMS magnitude on uniformly sampled real transitions. For the nonlinear probe use 8,400 training rows, 1,200 validation rows from other TRAIN worlds and 4,800 test rows in 96 separate worlds. Average two fits. R² uses the TRAIN mean as reference.

| Nonlinear input | Signed residual R² | Size R² |
|---|---:|---:|
| Prior | 0.1% | 22.9% |
| Corrected | 0.5% | 18.8% |
| Corrected minus prior | 0.4% | 22.5% |
| Prior and corrected | 0.3% | 24.6% |
| Screen difference projected to 256 | 9.7% | 35.4% |
| True residual projected to 256 | 51.8% | 92.4% |

[Regularized linear](ordinary.json) and [nonlinear](nonlinear.json) results agree on the distinction. The last row is a positive control. Much of the magnitude is already predictable before the observation. This is compatible with anticipation of hard scenes. It gives little evidence that the belief records the location and sign of the actual deviation. The denoiser's random perturbation is private to it, so a probe of Mamba alone cannot predict that component of the residual.

## What happens under movement

A follow-up on the ordinary panel scored every changed cell against stable, unoccupied cells in its frame. Exclude the player on either frame, non-overlap and map edges outside the grid. Occupancy means a creature or projectile in the simulator metadata. We do not identify individual creatures. The world-matched baseline uses the learned [camera matching table](../20261218_phase2/encode.py) with the recorded displacement. Its addresses matched the simulator's geometry on all 277,213 eligible pairs. The geometric check is for evaluation only. No detector was fitted.

| Positive cell | Frames | Screen difference | Forecast residual | Place-matched difference |
|---|---:|---:|---:|---:|
| Becomes occupied, moving | 899 | 68.9% | 96.3% | 97.4% |
| Becomes empty, moving | 911 | 45.6% | 80.9% | 97.2% |
| Becomes occupied, still | 1,155 | 96.9% | 97.3% | 96.9% |
| Becomes empty, still | 1,111 | 97.1% | 86.2% | 97.1% |
| Terrain changes, still | 336 | 96.7% | 72.5% | 96.7% |

The metric is the chance the positive cell has a larger squared difference than a negative in that same frame, averaged by frame. Just three moving frames had a qualifying terrain change. Forecast error on unchanged clear cells under camera motion fell to 0.00620 against 0.16705 for naive copying and 0.01064 for place matching. The forecast is an effective noise suppressor. It also suppresses some events one might want to remember precisely because it predicted them. This audit cannot establish downstream usefulness. [Paired intervals](motion.json)

## Neuroscience and the engineering inference

* Memory can reinstate and differentiate similar experience. [Lohnas et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC6077719/) measured both operations with human intracranial recordings. A reader can benefit from a familiar cue yet still have to distinguish many episodes evoked by it.
* During a human room-memory task, [Bein, Duncan and Davachi](https://www.nature.com/articles/s41467-020-17287-1) found changes associated with stronger left CA1–entorhinal coupling, weaker CA1–CA3 coupling and less correspondence between retrieved and viewed patterns. The connectivity evidence is correlational. [Aitken and Kok](https://www.nature.com/articles/s41467-022-31040-w) found that which information hippocampal signals represented changed during learning. Both findings caution against designing a permanent archive containing only errors.
* [Jordan and Keller](https://pubmed.ncbi.nlm.nih.gov/33091338/) observed opposing influences of movement and visual input in mouse V1. [Muzzu and Saleem](https://pmc.ncbi.nlm.nih.gov/articles/PMC8655498/) showed how sensory selectivity and locomotion modulation can account for some mismatch responses. A mismatch response alone does not uniquely identify a circuit computing subtraction.
* Copying query and key parameters once is an engineering hypothesis. [Reformer](https://arxiv.org/pdf/2001.04451) instead tied them throughout. None of these observations establishes copying matrices at initialization, storing a signed vector or gating a write by surprise as a biological law.

Keep observable evidence and the interpretation available together. Test whether comparison becomes useful through the ordinary objectives. These measurements give no reason to add a permanent recall task or a second denoising pass.
