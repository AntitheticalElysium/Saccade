# Phase 3 forensic replay • methods

[Protocol](PLAN.md) · [Original code and evaluation](../20261218_memory_in_belief/RESULTS.md) · [Delivery](delivery.md) · [Downstream stress test](local.md) · [Projection diagnostic](availability.md) · [Ranking and alignment](specificity.md)

These experiments inspect a completed run. The questions and subsets follow published results, with the later stress tests following earlier observations in this audit. No held-out replication or model selection claim. No weights of Saccade were updated. Numbers concern AP1 world 1 and one continuation seed. Intervals, unless stated otherwise, are descriptive 95% intervals from 10,000 paired resamples of whole worlds with each world's original case counts retained. Never treat the noise draws as independent worlds.

## Original intervention and exposure

[archive.py](archive.py) reconstructs the original 96 physical evaluation files, independently fits the same nearest-counter examples on every fifth pre-action frame of batches 0–3, validates real outcomes and checks published rates. A conflict is defined at the **visible increment**. The standard quantities are 1 for drinking, 6 for a cow and 4 for a ripe plant, capped at 9. A variable rule which is indistinguishable after clipping is standard-compatible. Changed rewards in the replay mean nonzero rewards excluding terminal transitions. Continuation log scores are conditional on the realized reward.

[labels.py](labels.py) recovers missing batches 5–8 with the original actions, seeds and simulator. [counts.py](counts.py) checks every logged stream assignment and frame count, including truncation, the 64-step boundary and the exact 12-sample draws used to update the place reader. The cross-life case definition is the [earlier strict opportunity](../20261218_request_audit/METHODS.md). An earlier observation in a different life and at a different interaction position identified the yield. The current life still allows multiple visible answers. The earlier source is the last such informative observation from another life and location. A change in a single 16-dimensional digit within 1,880 percept scalars is a small target. Counts are exposures, neither gradient shares nor a bound on learning. The other losses and later observations may contribute credit too.

## Corrected memory controls

In the [original evaluation](../20261218_memory_in_belief/evaluate.py) the shuffle permutes the entire world before applying the original row mask, letting a past address inherit future or reset-crossing content. The factual, denied and forced conditions do not use that permutation. [beliefs.py](beliefs.py) runs the actual frozen Mamba-3 model on the GPU in 256-frame chunks, resets at body boundaries and shares the first three mixers' outputs across conditions. The three later mixers have separate carries. The incoming sensory tape and eye choices are fixed. Native on/off belief paths matched the original implementation exactly in the same process on worlds 216, 239, 274 and 300. We score each chronological state once. There are 482,193 observations including initial and terminal frames, 480,000 scored outcome predictions. Our own direct tests are:

- On, no read, and only the output bias. Denying all entries while applying the layer still permits a learned bias.
- Prior lives denied while keeping same-life transitions. This changes the allocation as well as the evidence.
- Rotate the values by a random nonzero offset over only the current query's legal ordered entries. Keep each address, mask and head weight. When fewer than two are available no shuffle is possible. This is a per-query negative control and does not simulate a coherent alternative history.
- Only the fourth head reading the newest eligible transition with unit mass, all other heads empty. The trained value and output projections remain in place. It is a functional comparison with a delay line.

We reuse the trained read weights to compute age mass over all observations, and at the 752 question times separately. The reported forced minimum is the implied analytic weight with the actual null score and the single eligible score replaced by 30, as in the source code. The exact forced intervention in [delivery.py](delivery.py) instead gives each head unit mass. The [original age hook](../20261218_memory_in_belief/diagnose.py) continues to count world 216 after the four-world pass, including chunks outside the force time. We also report the same four worlds without duplication. [causal.py](causal.py) rebuilds the relevant eight-step recent cache from each treatment's own belief tape and scores all 752 counter forecasts with the trained world reader, recorded motion and paired draws, checking against the archived natural condition. The context harness is the same as the earlier experiment. This is teacher forcing, not policy play.

## Ranking and content

[binding.py](binding.py) computes queries from the actual lower layers at three checkpoints. At the interaction percept the outgoing command has yet to enter the recurrence. Every completed, nonterminal earlier-life visit of the corresponding type with a uniquely identifying visible increment counts as a relevant source. These evaluation labels never enter the model. The share conditional on a non-empty answer is computed by normalizing only the two softmax heads' legal source logits. It is separate from the true mass and from the single designated source. The arrays have per-world row IDs since the computation groups queries by chronological chunk. We check identity after reordering.

[specific.py](specific.py) changes only the state used to pose a question. The competing cues are the question seven steps earlier or at a previous interaction command at least eight steps earlier. Use the same allowed archive at the actual question time. The contrast measures selectivity of scores, not impact on a forecast. Scores may differ slightly with BF16 batch shape. [geometry.py](geometry.py) measures the singular spectrum in float64 for the stored matrices. The product is the linear part of the map when every head receives the same transition. Singular energy is a statement about weights, not activity.

[payload.py](payload.py) is an offline, privileged probe. Use pre- and post-observation digits of all 17,346 nonterminal resource events in the eight training batches. Train separate probes for food and drink. Give each the correct earlier event. Compare the two coarse counter slots, the full coarse pair, all V channels, V after the output projection and the fourth head alone. Build the same raw values as the training code from the two observations, action, outcome and termination. Use stored BF16 operands with FP32 linear algebra and round outputs to BF16. Report regularized ridge and average results across two MLP fits. Evaluate before and after separately and subtract, distinguishing exact pair recovery from correct increments. These are displayed increases, including capped cases. The probes differ in input dimensions and feature conditioning. Poor supervised access is not irreversible information loss.

## Causal localization

[delivery.py](delivery.py) takes 128 cases in the first eight variable evaluation worlds, at most 16 per world. All 128 happen to be drink or cow cases. It replays each chunk and saves the lower layers and the entering upper-layer states. It changes one read at a time. Alternative amounts come from the earlier [intervention audit](../20261218_request_audit/laws.json). Supply the same source with just the post-action coarse counter token exchanged for the nearest lighting match with that alternative digit in training batch 0. In four cases the factual sharp crop also covered the counter. The second control is a different, legal earlier-life DO transition picked without reference to its usefulness. It could contain other useful evidence. Denial uses a zero residual at that step. The eight-step check forces a read once and zeros subsequent reads through the interaction, comparing with no pulse in the same schedule. Relative movement is an L2 norm ratio. It cannot certify that the correct meaning survives.

Pilot checks encountered cross-process BF16 differences. The final matched interventions use the difference of two states recomputed in the same pass and apply that difference to the intact replay's prior. The paired effects use the same numerical path and other history. The original no-edit counter tokens reproduced exactly on all 128. The exact unit intervention and the separately archived forced run differ by one decoded answer of 512 draws. The original forced run uses a finite score, its own batching and a separately computed trajectory. See the raw RMS and output differences in [delivery.json](delivery.json). The three held draws exclude the one used for a single gradient direction. A modified belief with all earlier cache entries held fixed is a pathway diagnostic. It is different from the full causal replay.

[local.py](local.py) uses all 71 conflicting drink questions within those cases, from seven worlds. It changes the counter slot's last eight coarse readings and recomputes the current record, the prior temporal keys, both, or neither. Earlier history, measured position, command, actual glimpse and the unperturbed belief are fixed. The record-only switch is the S4D state supplied to the denoiser at the target. The temporal-only switch changes the cache's periphery inputs but keeps its S4D states intact. A separate switch changes earlier record inputs to the cache. Counterfactual readings use real donor tokens with the desired digit and closest lighting. In every case the desired-minus-one input is a fabricated count. This is a diagnostic of influence and never a viable policy. The stronger belief perturbation iterates 12 steps on the true target under draws 1–2, using only the current belief as an adjustable input. It clips to 50% of belief norm each step. The same final direction is also clipped to 10%. Primary reported numbers for that check are on draws 3–4. They are fresh noise, not fresh scenes. This is a local stress test with privileged supervision, not a proof about all possible Mamba states. No learned controller was fit with these labels.

## Reproducing the audit

Run from the project root in the original environment. Historical GPU results need the original checkpoints, cached observations, experimental packages, and simulation tapes.

```sh
p=artifacts/experiments
u=$p/20261218_memory_in_belief
a=$p/20261219_belief_audit
export PYTHONPATH=.:$u:$p/20261218_request_context:$p/20261218_phase2:$p/20261218_capability_reader
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MAMBA_DETERMINISTIC=1 JAX_PLATFORMS=cpu PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$a/run"
for task in labels counts archive geometry payload beliefs; do .venv/bin/python "$a/$task.py"; done
.venv/bin/python "$a/read_stats.py" --raw
.venv/bin/python "$a/delivery.py"
.venv/bin/python "$a/sensitivity.py" --raw
for task in local binding specific causal; do .venv/bin/python "$a/$task.py"; done
.venv/bin/python "$a/verify.py"
.venv/bin/python "$a/figure.py"
```

For saved reports use the compact NPZ files. `read_stats.py` and `sensitivity.py` default to saved data. `payload.py`, `local.py`, `binding.py`, `specific.py` and `causal.py` take `--report`. The digit decoder needs the fit token archive. The original experiment's raw evaluation outputs are local. The diagnostic code does not modify them.
