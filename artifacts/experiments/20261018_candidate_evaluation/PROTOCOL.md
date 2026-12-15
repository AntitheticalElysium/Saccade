# Existing-candidate evaluation and BC compatibility — fixed diagnostic protocol

Declared 2026-10-18 before computing new candidate/BC comparisons or fitting new readers. This follows the user's authorization to use CPU/GPU to evaluate current D/IC/PI candidates before choosing additional training. This is an exploratory assessment on **already opened** DEV data, not fresh confirmation. Existing protocols, checkpoints, NOTEBOOK, WHITEBOARD and sealed sets are preserved.

## Decision question

Can an existing frozen candidate improve BC's selected first action under the stored real simulator outcome distribution? Does reading graded consequences from the belief work better than reading emitted imagined HUD tokens? PI_ENTER's decision utility is unmeasured, so evaluate it as its own named variant. Scene persistence alone is not success.

## Fixed data and arms

- Exactly DV16's 200 roots selected by `dv16.load_roots`, seed20261030, eight real context frames, 17first actions, H16 with the **recorded open-loop continuation**. Match exact source IDs, raw labels and action alignment. Preserve `bc_action`, which the old loader omitted.
- Simulator outcome probabilities at H1/4/8/16 are already stored using32keys. They score choices only; no fitting, calibration or model selection uses these labels.
- Frozen D parent `paired_event/training/paired_u0000.pt`; IC s1/s2 `ic_u3000.pt`; PI s1/s2 `pi_u3000.pt`. Reuse existing native M4 HD/HL risk arrays rather than repeat those rollouts.
- Add PI_ENTER s1/s2 using the same PI, `innov_u1500.pt`, K4096 codebook and exact never-seen-entering rule. No content canvas replay, no appearance operator or architecture modification.
- Only new output directories: `artifacts/experiments/20261018_candidate_evaluation` and `artifacts/eda/candidate_evaluation_v1`.

## Choices and primary measurement

Primary operational rule: **BC-preserving ties**. If BC's action is among the minimum predicted-risk actions, keep it; otherwise choose uniformly among minimum-risk actions. Thus BC is overridden only for a strict model-predicted improvement. No margin tuning, action exclusion, test-derived sleep guard or root-dependent exception.

Primary: mean selected-action expected survival at H16, paired difference versus the root's stored BC action, episode-cluster bootstrap4000draws, seed2026101801. Use root-weighted point estimates and exactly matching bootstrap estimands. Report override fraction, SLEEP selection fraction, H1/4/8 outcomes under the **same** H16-selected actions, regret to action oracle, and per-episode support. Uniform-over-minima without BC preference is a secondary historical comparison. Full17actions is primary; escape-only is a named diagnostic, never the success criterion. HD and HL are reported separately, without picking the favorable one after results.

Stored BC is a sampled action from the collector, not a BC-argmax or a complete BC policy rollout. These first-action replacement outcomes do not establish closed-loop BC improvement. The action probabilities are survivor/death outcomes; native HD/HL readers forecast health changes, so do not report their values as calibrated death probabilities or compute a mislabeled death Brier score.

## Fixed graded-belief reader

Rebuild and serialize the **anchored ridge** R54b procedure for D, ICs1/s2 and PIs1/s2, with no MLP tuning. Same30000 TRAIN trajectory/start draws (seed20261054), s∈0..40, eight-frame contexts, same action alignment, same projected CLS-free Raw patch space and FP16 rounding, same shared HUD-cell design and λ=1e−3·(N×18). Targets are the observed future HUD tokens, k=1/2/3/4/6/8/12/16, not simulator death labels. No world or encoder optimizer.

The design is [root current HUD token192, frozen HUD-cell belief256, action belief256, cellonehot18, bias1]. Stream exact sufficient statistics; reuse XᵀX across horizons, solve inFP64, evaluate inFP32. Save coefficients, fit IDs, data/source pins, raw per-action per-horizon predicted health, per-root risks, and an algebraic/parity check. All30000 selected root contexts are alive;256 final k16targets follow terminal events, retained as in the historical procedure. Record TRAIN-only lineage from the long ledger. The reader is deterministic; it is not a new world-model training run.

Risk remains R54's max_k positive predicted loss from the root's decoded health. This is a direct, no-imagination consequence chooser. Native world rollout risks versus this readout distinguish access to consequence information from useful generated futures. Correct the old point/interval estimand mismatch: primary selection value and secondary AUC both use mean-root estimands, with pair-weighted AUC separately named.

## GPU execution, validation and cost

One GPU process at a time; fixed fourCPUthreads. Frozen modules eval-mode, requires_gradfalse, BF16/IEEE as existing inference, TF32off; no original buffer/weight writes. Verify GPU availability and original source/checkpoint hashes before/after. Preserve all failures and resumable per-model files.

First validate the new wrapper against existing D/PI feature and risk functions on fixed small inputs. Reader sufficient-statistic optimization must match a monolithic tiny ridge calculation. PI_ENTER with innovation disabled must reproduce plain PI for identical random tapes; verify context/action and health-reader identity. These are correctness checks, not scientific gates.

PI_ENTER first uses M4 on all200roots; save per-sample health trajectories and timing so M1is a nested secondary. No result-selected root truncation. Additional M16sampling is conditional on a genuine unresolved MonteCarlo question, not automatically required by every negative. Record warm GPU inference time and peakallocatedmemory separately from loading, feature/label fitting, encoding and CPU bookkeeping.

## Interpretation and next action

A resolved positive paired survival difference supports this offline BC replacement on this selected panel; it does not prove actor or general control gain. If no candidate improves BC, report the negative and failure strata; do not plug a demonstrably worse risk chooser into BC. If a belief head improves choices but the emitted rollout does not, credit belief/readout rather than imagination. Any next closed-loop controller needs a fixed deployable continuation policy and fresh declared simulator seeds; stored future-recorded action tapes are not available online.

Additional training is a later decision. Verify exact D/IC/PI ancestry, objective, context, sampler and update budget before attributing a deficit to too little fine-tuning or different recipes. Memory changes require a missing-history or history-use diagnosis; self-fed training addresses a different exposure failure. Primary literature on long-context Mamba and teacher/self-fed recipes must be read before changing either. This protocol does not launch world retraining or a Long-Mamba implementation.
