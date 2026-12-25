# Joint initialization ran successfully and missed both prediction gates

20 December 2026 · AP1 world 1 · [Plan](PLAN.md) · [Locked comparisons](LOCK.md) · [Schedule](SCHEDULE.md) · [Exact forward path and reproduction](METHODS.md) · [Belief and neuroscience](INNOVATION.md)

**Decision. Keep the experimental changes out of canonical Saccade.** The initial correspondence helped the system recognize an executed command. It did not show that the right earlier encounter was being used. Adding the score to all three readers made returns to previously changed places substantially worse. The large apparent gains against unrelated initial codes were mostly absent against simply omitting the added score. The exploratory gaze controls found a separate failure in the way this pilot applies a memory answer to v3521.

```text
                                completed encounters
                             previous view, action, prior
                                         │
                 copy K into three separate Q maps once
                  /                      │                         \
   Spatial prediction              Eye before crop               Mamba after crop
   same place only                 current view                    percept and outcome
   + local request                 + scene request                 + mid-stack request
          │                             │                               │
   +3.95% return error             common answer              older matches scrambled
   vs no added score               displaces gaze             with no loss of quality
```

## What actually ran

Three 144-update continuations with 36,864 observed positions per arm. Live 80/20 learned/uniform looks during training and 100% learned at test except initial looks after reset. Each arm chose the real crops it received. Actions came from the recorded policies. The Mamba and gaze readouts start with zero output projections. The spatial reader starts trained. The copied part of the address uses only fields shared by the cue and the historical row. One writer, three independent readers, four 32-channel heads each. Nothing forces them to stay aligned. Every other part of the experimental system is common. There is no event supervision or added recall loss.

The three runs have identical external histories and random draws. They change what the agent sees through its eye. On 96 disjoint test maps each final model saw 49,152 positions. Estimated uncertainty reflects maps under one fit per arm. No actor, dream test, qualification or from-scratch AP1 training is implied. The setup is an experimental joint continuation with trainable read paths and a simplified eye teacher. It does not measure superiority over unmodified AP1.

| Held-out metric | Copied maps | Independent maps | No added score |
|---|---:|---:|---:|
| Return after >8 steps, periphery MSE ↓ | 0.017417 | 0.017321 | **0.016755** |
| Next reward and survival, log score ↑ | **−0.095278** | −0.096953 | −0.096366 |
| Return to a previously seen change, MSE ↓ | 0.021798 | 0.021677 | **0.019225** |
| Entire periphery, MSE ↓ | **0.006724** | 0.006846 | 0.006774 |
| Selected fine tokens, MSE ↓ | 0.002813 | 0.003336 | **0.002752** |
| Whole ramped flow, G1 ↓ | **0.001960** | 0.002076 | 0.001968 |
| Changed reward, joint log score ↑ | −0.8120 | **−0.8088** | −0.8236 |
| Death, joint log score ↑ | −3.1946 | **−2.9453** | −3.4835 |

The two primary decisions use 97.5% intervals over 10,000 paired whole-world draws. The remaining 95% intervals are descriptive. Best point estimates are bold. [All metrics](integrated.json) and [world totals](world_pairs.npz)

* **74,754 returning cells.** Copy versus independent +0.55% [−0.73, +1.82] error. Copy versus no added score **+3.95% [+1.90, +6.19]**. The latter worsened in 64/96 worlds. Omitting any single world gives +3.27 to +4.05%.
* **48,910 next outcomes.** Copy improved by 0.001675 [−0.000038, +0.003305] nats versus independent and 0.001088 [−0.000135, +0.002378] versus no added score. Neither clears the specified bar. There are 3,996 changed-reward observations and only 146 deaths. The effect on deaths changes sign across the controls.
* **Flow guard passed.** −5.59% [−6.19, −4.97] against independent, −0.40% [−0.90, +0.14] against no extra score. Crop targets change with the agent's decisions. Mean total variation of the 49-way look distribution between copied and independent policies was 0.50. A model can shift its own fine-token test.
* **Localization after seeing the result.** Error versus no added score rose by 8.03% on 21,016 cells returning across lives and 0.87% on 53,738 within life. On 4,794 returns to cells the agent had seen change, the cost was **+13.39% [8.75, 18.83]**, worse in 70 worlds. All these examples were awake. It persisted within lives (+14.81%) and across lives (+12.28%). These are returns after a witnessed change, not accuracy at the instant an unseen change happens. [Subgroups](split.json)
* **The strongest need was sparse.** Replaying the commands against the simulator reproduced positions and death flags. Only 10 training and 14 evaluation examples had an unambiguous yield demonstration in another life at another location and residual uncertainty in this life. Only six training and ten test results in that set differed from the default law. This run can reject the present shared implementation for the tested regime. It cannot settle slow learning of cross-life laws. [Counts](exposure.json)

## Identifying what the extra address did

All three paths received gradients and read legal evidence. Within a fixed model the second set of tests removes only the added score or rotates it within older eligible entries while retaining the base reader. They hold the preceding tape, action, current query evidence and corruption fixed. These are local tests. They do not assign all between-run differences to one reader.

* **Spatial.** In the copied model the added term worsened return error by 0.80% [0.37, 1.25] on 20,496 probed returns and by 7.67% [2.74, 13.82] on the 1,310 probed changed returns. Rotating the extra score among old rows instead gave differences of +0.03% [−0.13, +0.19] and +0.11% [−1.85, +1.95]. The cost is clearer when the term is present than when it is assigned to any particular older donor. The established spatial path already knows where to read. The added term rewards a similar whole transition whether or not it identifies the latest local evidence.
* **Mamba.** The copied score raised average mass on same-command entries from 9.6% to 15.4%, while total nonempty mass fell from 75.2% to 48.8%. Mass on earlier lives fell from 14.5% to 10.3%. Adding the score improved the 47,475 within-chunk forecasts by 0.000174 nats [0.000094, 0.000253]. Rotating old scores improved it again by 0.000104 [0.000046, 0.000161]. Disabling the entire Mamba read improved it by **0.001117** [0.000861, 0.001383]. The independent and absent arms improved by 0.000932 and 0.000745 under that last intervention too. One plausible explanation is that the score helped suppress an initially harmful reply. No gain from the identity of those older matches was established.
* **Eye.** Dropping the added score shifted the copied policy by 0.046 in total variation and changed 25.6% of 375 paired sampled looks under the same inverse-CDF variates. Changed draws are not the same as total variation. Neither visual nor outcome credit improved clearly from this link. Removing the entire response shifted the distribution by 0.863. This prompted a further check below.

## How recognition and evidence separate

![Scores of the address and separate information tests](two_questions.png)

The left panel isolates the extra term on fixed AP1 histories after a command. The full readers also use other terms and the world reader normally restricts its candidates to the same place. The right panel gives a diagnostic decoder the exact historical transition in advance. No test labels entered the joint models.

On the archive, a repeated command was the top match under all three copied codes on 752/752 questions. The highest-ranked encounter actually demonstrated the relevant yield in 21.1% for Mamba, 4.8% for the eye and 30.3% for the spatial code alone. With independent maps these were 1.5%, 0% and 0.7%. Reconstructing the actual starting code gave 21.1% already. Moving the question to the observation *before* the command reduced the copy results to 2.1%, 1.1% and 0.9%. Even after the command, informative earlier entries attracted only about 2.1%, 1.4% and 2.4% of the isolated per-head softmax mass. There is no evidence of prospective recall here. [Starting draw](address_init.json) · [Copy](address_copy.json) · [Independent](address_independent.json)

With ideal supplied access the trained value projections made the amount of the increment decodable on only 21.9% of trials for Mamba and 24.1% for gaze. The type-only control gets 24.7%. Reusing the after-view projection on each periphery and differencing those outputs gave 88.2% and 65.0%. Applying the same projection to the denoiser residual gave 82.0% and 68.9%. The difference between retaining the whole value and exposing a pure difference matters. When all other channels stayed superimposed, reusing opposite weights for the two peripheries reached only 51.5% and 21.9%. Keeping half the original channels and giving the other half to the difference gave 77.4% and 48.7%. None of these substitutions was made during any of the joint runs. They show what a fitted decoder can recover with perfect access. Agent-level benefit remains untested. [Copy](values_copy.json) · [Independent](values_independent.json) · [No added score](values_absent.json)

[Does Mamba already supply the innovation?](INNOVATION.md) The corrected state has some information. It was a poor substitute for preserving the observation itself. The learned predictor was a good control for camera movement and a poor detector of some predictable edits. The evidence favors comparing like sensory representations while leaving the original observations available.

## The eye learned a common response

This is a failure of the tested modulation and training regime. It also happens with the added score disabled. AP1's existing eye has no such global memory modulation.

At the held-out frames the learned eye's probability of covering at least one visible creature or projectile was 13.0%, 16.2%, and 14.9% for copy, independent and no added score respectively. Uniform would give 19.7% on the same 30,010 eligible noninitial frames. These labels measure coverage, not the training objective. [All-world behavior](behavior.json)

In the follow-up the three models each replayed the same 32 worlds from their own live histories. We verified all gaze probabilities against their saved tapes. At 508 eligible sites the teacher scores alternative real looks and their consequences. In 326, an occupied cell was visible. For the copied model, replacing its eye answer with another world's gave 14.2% coverage, equal to the original 14.2%. Removing its answer gave 48.4%, a gain of 34.2 points [30.0, 38.2]. The next-outcome log score improved by 0.0227 [0.0017, 0.0517] nats. The visual improvement of 0.00194 [−0.00051, 0.00446] is unresolved. The other two control arms also regained coverage when the answer was removed. The remaining common state includes the model's own earlier gazes and Mamba reads. This is not the result of re-running the unmodified AP1 eye for a lifetime. [Copied](look_copy.json) · [Independent](look_independent.json) · [No score](look_absent.json)

**Mechanism.** Each window's visual features h are multiplied by (1 + m), where m is the 48-channel projected scene answer. In copy, the squared norm of the average m divided by the average squared norm was 98.3%. 46.6% of the multipliers were negative. Independent and no-score runs had 98.5% and 98.1% in their means. A component common across scenes can change what the scorer does everywhere, regardless of which encounter the agent needs. [Measured responses](responses.json)

To test this directly, estimate the common answer from the other 24 worlds in each eight-world fold. Do the following interventions **after training** with the same history, previous action, belief, visual features, corruption and random choice. [Protocol](OFFSET.md) · [Results by fold](offset.json)

| Copied model | Coverage | TV from no modulation ↓ | Outcome log score ↑ | Visual log score ↑ |
|---|---:|---:|---:|---:|
| Trained answer | 14.2% | 0.843 | −0.10255 | −2.55150 |
| Just the common component | 12.9% | 0.858 | −0.10224 | −2.55111 |
| Just the remaining deviation | 48.4% | 0.063 | −0.07884 | −2.55016 |
| No answer | 48.4% | 0.000 | −0.07987 | −2.54955 |

The common answer alone reproduced the loss in all four batches. Removing it restored coverage in each. The remainder is close to the unmodulated policy. Its slight outcome edge over no answer is not an established benefit. This does not identify why this training procedure learned such an offset. Four crops per site, two updates per batch, frozen original scorer, short continuation and direct multiplicative modulation are all common across arms. No claim of a unique training cause follows. The held-out offsets are never a deployable calibration.

## Reproducibility and next decision

* All three world optimizers advanced 15,625 → 15,769. Each gaze optimizer advanced 288 times over 1,118 live teaching sites. All 70 original belief tensors, all 16 spatial-reader tensors, 99 of 102 non-place denoiser tensors, TSP, outcome and pixel weights changed. All 22 perception and 40 fixed value-store tensors stayed exact. Both active arms had nonzero common-write, spatial and eye request gradients on 144 updates and belief request gradients on 143. The zero output initially blocked one belief request update. The disabled controls had zero added-map gradients throughout. [Checkpoint hashes and changes](lineage.json)
* All 432 training steps completed. Mean measured update times were 4.66, 4.35, 4.33 seconds respectively, with 3.10 GiB maximum allocation reported by the GPU allocator. This is unoptimized experimental code on a shared laptop. Training order, warm-up, wall-clock variation and computing the then-disabled term preclude interpreting those differences as deployment overhead.
* The conditional gaze check first failed on five ablated draws in the disabled arm. Replaying the very same online inputs instead of recomputing projected keys in a different batch shape repaired the exact negative control. Across all 147,456 evaluated positions, replays matched the original probability tapes exactly. The primary results and all original live and uniform teacher scores stayed unchanged. The current checks require exact agreement of the disabled interventions on the sampled crops, gaze distributions, belief scores and physical predictions. See [reproduction and limitations](METHODS.md).
* **Next experiment, pending discussion.** Leave spatial queries intact. Keep the published look path. If trying the address again, start with only Mamba and make the comparison accessible at fixed width. For a subset of value channels initialize the two compatible sensory projections with opposite signs from the same random matrix, then let them train independently. Keep the original observations available and separate the space-aligned part from unregistered views. This comparison has only been tested as a diagnostic. A live test must beat the otherwise identical reader and the read-off intervention through the original losses. For gaze, first require the right memory to outperform a matched uninformative response on held-out crop credit. Avoid a new recall loss, event label, extra predictor or hand-selected rule.
