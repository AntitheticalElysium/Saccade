# Independent assessment of the frozen-state control

2026-10-17. Read-only source review plus bounded CPU diagnostics. No GPU, real-model forward passes, fitting, training, simulator calls, active-file edits or sealed-data access. Source snapshots and hashes are saved separately because Claude's implementation is evolving during review. FD = fresh predictor on frozen full-arm deployed tokens; FB = frozen backbone-LN; J = original joint predictor.

```mermaid
flowchart LR
    F[FD versus J] --> L[Can a fresh predictor learn the final fixed interface?]
    L -. does not isolate .-> C[Target drift / BN cohorts / initialization / optimization coupling]
    R[E1 relative linear future-cell AP] --> M[E2 expected future locations]
    M -. additional evidence needed .-> S[Coherent joint stochastic samples]
    S --> D[Calibrated action consequences and better decisions]
```

**Assessment:** this is a useful conditional learnability control, not a complete three-way causal isolation of co-adaptation, projector information loss and objective failure. Two evaluation problems need attention before strong readings: an actual AP tie-handling defect, and a C-BN cohort that does not reproduce the full arm's training. Retention alone cannot establish correct dynamics, and a high pooled attack AUC can coexist with zero action discrimination.

## What is sound, and what is actually matched

The [trainer](../20261016_spatial_encoder/raw_predictor.py) correctly freezes encoder/projector parameters, keeps them in evaluation mode, encodes under `no_grad`, and optimizes only the predictor. Saved BN buffers are therefore fixed. Backbone-LN and projected-state paths are explicit. No frozen-state implementation bug was found.

FD and Raw share architecture, nominal loss/schedule, two transitions per 128 four-frame windows, and the same separately seeded `JointSampler`. CPU reconstruction confirms **all 57 predictor tensors / 1,948,036 parameters start bitwise identically at both seeds**. J differs in 31 tensors, because patch-projector initialization advances the outer RNG before predictor construction; the current preregistration acknowledges this. `ModelBundle.create` preserves the outer RNG. Historical sampler parity is source-supported; predictor checkpoints do not save the sampler state or a hashed encoder contract. [Initialization evidence](../../eda/frozen_state_audit_v1/initialization_cpu.json)

FD–J also changes the entire target history: FD gets 10k updates in the final stationary space, whereas J learns while its inputs and targets evolve. Matching predictor-update counts does not match their training history or total encoder-plus-predictor compute. J uses bf16, train-mode BN, auxiliary objectives and clipping over **all** modules; FD uses FP32 extracted states and clips only the predictor. All 201 logged full-arm points at each seed exceed clip 1.0. Between 1k and 4k, median global clipping multipliers are .440/.477; Raw's logged points in that interval never clip. AdamW moderates simple gradient-scale effects, so these are demonstrated optimization differences, not a measured cause. [Log audit](../../eda/frozen_state_audit_v1/optimizer_log_audit.json)

| Outcome | Defensible interpretation |
|---|---|
| FD improves over J | The final deployed interface does not necessarily force this predictor to erase. The joint setup/history is implicated; target gradients specifically are not isolated. |
| FD fails, FB improves | This projector/BN/scale interface makes the task harder under the fixed predictor, objective and budget. This does not prove irreversible information loss. |
| Both fail while Raw succeeds | Feature-dependent predictor/objective difficulty remains. Static backbone decoding does not establish predictive sufficiency or isolate a backbone defect. |

Raw/backbone tokens have per-token LN; projected tokens do not. Consequently the relative strength of fixed MSE and 0.1 router CE changes with state scale. Success on one state does **not** exonerate the objective on another, or show that it learns rare consequences.

## C-BN: confirmed design/code disagreement

The full joint arm concatenates **128 clean + 32 augmented windows** before encoding and projection: BN sees **640 frames / 51,840 patches**, including 20% augmented views. The registered C-BN cohort has only 512 clean frames / 41,472 patches. A negative clean-only test cannot rule out the actual full-arm normalization mismatch. [Training code](../20261016_spatial_encoder/spatial_encoder.py:154)

There is also an implementation trap: `PatchState.__call__` projects inside 256-frame chunks. Switching that projector to train mode would split the intended cohort. Reproducing the joint cohort requires collecting the backbone tokens first and applying a private projector copy once, with the original augmentation mixture; discard buffer updates. No C-BN implementation was available in the reviewed snapshot, so this is not a claim that its eventual code makes that mistake.

Even a positive test establishes mode/cohort sensitivity, not the absence of co-adaptation. Train-mode statistics include target-future frames; they change the conditional information available to an input. This also limits R63's “not distribution shift” wording: same-corpus DEV windows reduce collector shift but do not remove train/eval normalization differences or pseudo-label bias.

## E1/E2: serious measurement and interpretation limits

**Confirmed AP defect.** The shared [AP function](../20261016_spatial_encoder/spatial_eval_v2.py:77) does not group ties. Four equal scores yield AP 1.0 for labels `[1,1,0,0]`, versus .4167 after reordering those examples; threshold-grouped AP is .5 for both. E1 structurally repeats expected/copy scores across up to five future keys with different labels. E2's finite-frequency baseline has many ties. This can affect comparisons and bootstrap gates. Existing aggregate R63 outputs cannot establish the numerical impact; preserve them and verify corrected per-unit AP before causal verdicts. [CPU counterexamples](../../eda/frozen_state_audit_v1/metric_falsifiers.json)

**E1 is relative linear next-cell decodability.** Its readers predict *future* labels at screen coordinates, not root-mob labels. Ratio 1 therefore does not prove all input information survived, and a lower ratio does not prove information was destroyed. Nonlinear recoding, conditioning, camera movement and actual motion matter. Full-s1 expected/copy AP is .0527/.2006; Raw-s1 .2478/.2810. Absolute AP must accompany ratios. FD–J shares the same final copy denominator, making it cleaner than cross-encoder ratio comparisons. The [prior fixed 5NN audit](../20261016_independent_open_questions/REPORT.md) recovered zombie AP .766 from MoP-s1's deployed state; it does not establish recovery from these imagined states, but reinforces the need to qualify fixed-ridge negatives.

**E2 improves the question but is not yet a stochastic-world test.**

- Refitted predicted-state scores are compared with a *transferred* real-state reader on remapped root tokens. A gain can reflect readout compatibility. A similarly refitted remapped-copy control would make the motion claim cleaner.
- `shift_of` infers displacement by minimizing tile mismatch; it is not a saved camera field. Homogeneous maps tie all five shifts and default to zero. Alignment ambiguity needs a denominator or confident-alignment sensitivity check.
- Four sibling futures give a noisy LOO frequency reference, not an aleatoric ceiling. The recorded CPU counterexample gives true-probability AP .56 versus LOO .425, independently of the AP bug.
- Correct expected occupancies do not establish coherent samples. The existing sampler selects heads **independently per patch**. With one object equally likely at two cells, perfect marginals can produce missing or duplicated objects on half the samples. A sampler-only CPU control demonstrates this structural distinction; it does not measure any trained checkpoint's defect rate. [Sampling control](../../eda/frozen_state_audit_v1/sampling_counterexample.json)

Episode-grouped cross-fitting and paired episode bootstrap are appropriate. Their new E1/E2 implementation was not available to certify. Use identical folds/units, retain full-precision scores, and recompute numerator and denominator within each bootstrap. The staging rule's “not below Raw” (CI upper bound≥0) is failure to establish inferiority, **not** noninferiority. Wide intervals can skip FB while leaving a material Raw gap unresolved. Likewise, a CI containing zero is not equivalence.

## Consequences: a new falsification of the proposed interpretation

The new [consequence implementation](../20261016_spatial_encoder/consequence_check.py:88) correctly cross-fits by episode, fits next shown health then subtracts observed current health, and uses negative Δh for attack AUC. This resolves the original registration's ambiguity about predicting a difference from a next-state snapshot alone. COPY additionally receives 17 action-one-hot features; that conservative baseline change should be explicit.

However, a refitted HUD reader measures supervised accessibility in those coordinates, not faithful rendering of health. Pooled attack AUC can mostly identify dangerous roots. My prespecified label-only control repeats **adjacent-zombie count across all 17 actions**:

| Population | Global attack AUC | Within-root action AUC |
|---|---:|---:|
| All 1,002 roots / 143 episodes | **.8723** | **.5000** |
| Existing 113 TEST roots | .8610 | .5000 |

No reader was fitted. The all-root panel contains 471 attack units / 44 episodes, but only 44 roots / 40 episodes have both attacking and non-attacking actions; TEST has only five such roots / four episodes. Thus positive pooled-AUC differences alone cannot establish useful action consequences. Survivor conditioning excludes only eight fatal key outcomes in two units here, none in the registered split: a scope limit, not the dominant explanation. [Compact evidence](../../eda/frozen_state_audit_v1/consequence_summary.json)

## Implications and cheap checks

Before strong interpretation, use tie-aware AP and retain absolute scores; reproduce the actual C-BN cohort; compare E2 against a reader-matched persistence baseline; report within-root action ordering for the existing consequence predictions. These are evaluation checks on existing checkpoints/outputs, not reasons to change architecture or launch another training run.

The central gate remains **correct future locations and calibrated, coherent samples that improve choices**, including recursion. FD can settle whether the final projected interface is learnable under this recipe. It cannot alone establish the cause of joint-training degradation, absolve the objective, or turn mob retention into successful stochastic dynamics. No BN→LN or detached-target experiment is recommended by this audit.

All new code and outputs are under this directory and `artifacts/eda/frozen_state_audit_v1/`. `SOURCE_SNAPSHOT.json`, `ADDITIONAL_SOURCES.json` and `MANIFEST.json` identify the reviewed versions and evidence. Existing experiments and results remain untouched.
