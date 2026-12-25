# What Phase 2 tests

[Design](../../../saccade/design/EYE_AND_MEMORY.md) · [Plan](PLAN.md) · [Decisions before training](LOCK.md) · [Controls before scoring](CONTROLS.md) · [Separate validation analysis](VALIDATION.md)

## Fixed acquisition

[collect.py](collect.py) samples 216 persistent Classic worlds from nine independent reset batches. Each world contributes exactly 5,000 actions. Half keep standard laws. The other half draw water, cow and plant yields. The original expert acts with 10%, 25%, 50% or 100% random commands in 13, 5, 3 and 3 of every 24 lanes. This approximates the original mix by transition. [Acquisition manifest](acquisition.json) includes map digests, rules, split, verified life counts and the three checkpoint hashes.

Each death produces a separate terminal observation before the new body. The collector checks fields surviving death and fields reset, including creatures and their health. There are 1,084,951 observations, 4,736 deaths and 4,603 lives with the original anchor, including first lives. A death on the final action has no later life. We isolate 348 displaced respawns (47,292 observations) instead of handing the agent an offset. A verifier uses simulator truth for the boundary between coordinate frames. Tests are conditional on that registration succeeding. Neither learned relocalization nor uncertain odometry is evaluated.

[encode.py](encode.py) runs the published v3521 eye of AP1 world 1, checkpoint 10. Use uniform fixation on the initial observation and sample the published probabilities thereafter. The eye, Mamba and record follow the acquired trajectory and reset with the body. No refixation or eye optimization. Cache the reduced periphery, lighting, one acquired sharp crop and fixation, prior belief and a fixed four-depth sensory encoding. Raw RGB for replay stays outside the reader. The projection uses the real denoiser with fixed 7/8 signal noise per observation, empty history, neutral command, no previous place read and the actual crop. We keep the frozen value basis in FP16. These independent encodings deliberately do not store the denoiser's prior beliefs about that location. No subsequent read changes a factual source.

[layout.py](layout.py) factors the frozen learned location table into a sorted multimap. All 3,844 passing source/destination slot pairs have consistent translations. There are 62 world slots per observation. The HUD and player slot are outside that map. Time is retained for **every** matching observation including temporary obstructions. Use only observations through t−5 for ordinary access, with flush on death, within a verified coordinate frame. The measured displacement fixes the address. A different writer, pose error and dreamed movement remain separate questions.

## One memory, two kinds of question

```text
 camera correspondence ──► all observations at a location, retained individually
                                    │
  previous periphery + command ────►│  learned cue match
  local sensory/transition data ───►│  learned key, with age and match quality
  current physical hidden state ───►│  learned request, with an empty answer available
                                    ▼
                         weighted sum of actual evidence
                                    │
                   value adaptation and AP1 injection
                                    ▼
          later denoiser layers can ask again ──► physical prediction
```

The [reader](reader.py) projects the preceding periphery and incoming command through the same network on the query and source sides. Their normalized dot product, times a learned positive scale, enters the logit additively. The other term is a learned 24-dimensional query-key dot product divided by √24. The source key uses local periphery, fixation coverage, lighting, measured transition, incoming command, reward, termination, log age and camera similarity. Only **past sources** can use observed consequences. No outcome is provided with a requested forecast. Attention normalizes over these observations plus a learned empty score. All cells are queried regardless of how cases will be graded. Shared parameters produce four reads, each with its own initially identity 16-channel value adapter. AP1 injects the answer in two successive blocks per read.

The trained restricted arm reuses the query state at the first read throughout each denoising pass. It still has four depth-specific value representations and the same count of trainable parameters. The same-depth diagnostic supplies later queries from an extra memory-free computation, while the physical decoder continues to receive the answers. It isolates feedback within a single pass. The earlier diffusion steps are still allowed to have influenced the current sample.

- **Present prediction.** At a real return, expose the command and pose, the preceding sensory cue, prior Mamba and S4D state, and the genuine preceding eight observations. Rebuild the temporal keys with no place injection in that common prefix. Each treatment alters only the read at the target step. A separate cold condition zeros both fast states and removes temporal keys. It retains the pose, command and antecedent.
- **Retrospective rehearsal.** At the end of a world, start a cold request with the actual preceding periphery, incoming command and pose of an earlier observation. Include both historical answers and every later registered observation. Age is relative to the end for both questions. The target's time or address in the archive is never a cue. There is no role bit. The antecedent is a literal copy of an acquired signal. That deliberately makes recognition possible. This is a generous prompted recall test, with no test of generating the question spontaneously.

The denoiser starts at pure noise. Training differentiates the first physical prediction through all four reads. Evaluation runs all four shortcut steps. Neither task gives a clean target crop to the predictor. The frozen checkpoint supplies the encoder, decoder, Mamba, eye and record. [fit.py](fit.py) updates only the 97,994 reader parameters through latent periphery MSE on all eligible returning sites. Eligibility is measurable from motion and history, without game labels. Each frame has equal weight. Half the training frames are sampled uniformly from eligible steps, the rest from the highest fifth of disagreement between the earliest and latest previously acquired features. This enrichment has no access to the eventual answer. It never filters test rows.

We fit two arms in the same loop with identical starts per seed, paired data and identical noise. Two epochs of 96 worlds × 96 frame questions yield 18,432 frames per fit. Each optimizer update uses 8 present, 4 cold present and 4 retrospective requests. The effective batch stays at 16 across microbatches. The [actual exposure audit](demand.json) replays those four schedules, reporting cell counts and normalized shares of target weight. Count of weighted sites is distinct from gradient magnitude. For prospective examples the end-of-world comparison is descriptive only.

## Verification

- [Preflight](check.json) found no effect of changing future values on the tested forecast. The closed form of S4D agreed with the native scan within 1.01e−5. The common-prefix forecast differed by RMS 0.002345 from a batched BF16 reference without place injection. A finite difference along the final value adapter gradient gave 0.002258 against 0.002255. Every trainable tensor received gradients. Source and world weights stay frozen.
- Unordered GPU additions during provisional validation occasionally changed one terrain decision. [score.py](score.py) now sums ragged contributions in chronological order. Exact repeats of labels and MSE passed on validation worlds 96 and 117 for all diagnostic arms, one seed and two draws. Both trained seeds then ran four draws on the complete selections in these worlds before test. GPU training itself need not be bit-reproducible.
- [bank_check.py](bank_check.py) checks the matched ridge reference against the native chunked solver and direct pose matching. Across six validation prefixes with 235–5,002 observations and 24–1,177 poses, the [largest relative error](bank_check.json) was 7.0e−6. The reference uses the two learned blend coefficients, four old stores, their write weights and priors, with the **same independently encoded observations and address eligibility** as the other treatments. All arms omit the recent-rival veto, nonspatial memory and prefix place reads. No comparison here is a full streaming AP1 replacement.
- [audit_cases.py](audit_cases.py) rechecks location, visibility, both outcomes and prior availability by separately reconstructing the geometry from scoring labels. No target cell is visible in the preceding eight views on either task. On all 568 matched requests the full preceding periphery and incoming command identified exactly one source. [cases.npz](cases.npz) retains this audit.

## Inference and limits

Group by whole world. Average the two fits and the four common draws inside a case. For paired recall first require both answers correct in the *same* fit and draw. Reuse the same noise between the two questions. Resample worlds with their original case counts 10,000 times. The three primary gains use two-sided 98⅓% intervals. Stable and unrelated guardrails use one-sided 95% lower bounds against −1 percentage point. Other intervals are descriptive 95%. Variation across future training seeds is outside these intervals. Selected cases are intentionally enriched. Ordinary frames are sampled separately at two per world, among registered, nonterminal frames after eight steps.

The experiment cannot establish a capacity limit, real-world task necessity, action benefit, economical storage, autonomous recall, eye learning, dreams, generalization beyond the spatial filter or performance after joint AP1 development. Nor does revising a current answer establish that the world models the reason the place changed.
## Reproduction

From the project root with the repository environment, the AP1 world-1 checkpoint, the prior age-blend and S1 reader in the locations pinned by [encode.py](encode.py), [reference.py](reference.py) and [score.py](score.py). The evaluation uses the local GPU. Set the thread caps before importing the ML frameworks. For an independent rerun use an empty experiment run directory. The scripts preserve completed batches and final weights.

```sh
b=artifacts/experiments/20261218_phase2
export PYTHONPATH=. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export JAX_PLATFORMS=cpu MAMBA_DETERMINISTIC=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
.venv/bin/python "$b/collect.py"
.venv/bin/python "$b/encode.py"
.venv/bin/python "$b/acquisition.py"
.venv/bin/python "$b/layout.py"
.venv/bin/python "$b/cohorts.py"
.venv/bin/python "$b/demand.py"
bash "$b/gate.sh"
.venv/bin/python "$b/fit.py"
bash "$b/evaluate.sh"
.venv/bin/python "$b/bank_check.py"
.venv/bin/python "$b/audit_cases.py"
.venv/bin/python "$b/prevalence.py"
.venv/bin/python "$b/margins.py"
.venv/bin/python "$b/sensitivity.py"
.venv/bin/python "$b/analyze.py" --raw
.venv/bin/python "$b/summarize_validation.py" --raw
```

The isolated FP32 sensitivity calculations used the same two final readers, one process per parity of validation world on CPU. They make no changes to the GPU comparisons. They have one physical draw per query, so compare only within that diagnostic.

To regenerate summary statistics **without** a GPU, weights or archived pixels, use the committed arrays.

```sh
b=artifacts/experiments/20261218_phase2
export OPENBLAS_NUM_THREADS=1
.venv/bin/python "$b/analyze.py"
.venv/bin/python "$b/summarize_validation.py"
.venv/bin/python "$b/verify.py"
.venv/bin/python "$b/figure.py"
```

[paired.npz](paired.npz) has one row per question with group prefixes p (present) and b (historical), separate arm and draw axes, and hard terrain predictions, MSE, probabilities, probe checks, read weights and control counts. The b rows alternate earlier and later. Columns ending in 0 or 1 distinguish the trained fits. The read-weight summaries refer to the final sampling step. [sensitivity.npz](sensitivity.npz) contains validation-only objective and decision rows. Local trajectories, checkpoint copies, activation caches and raw logs stay out of git.
