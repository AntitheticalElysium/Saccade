# P1-F4 independent prelaunch review

2026-11-07, live setup reviewed around 00:06-00:20 AEDT. Claude is still editing
and running the preflight. This is a source-bound review of the current snapshot,
not a claim that the final launch package is sealed or its GPU checks completed.
No training/evaluation jobs were started, stopped or changed by this review.

## Verdict

Support F4 as the next **combined recipe experiment**, subject to completing its
own preflight, evaluating its actual shortcut path, and sealing the final files.
The core shortcut mathematics and dense-attention interfaces passed the checks
below. No need for another speculative architecture change before this run.

Two interpretations must be fixed: this run cannot isolate the benefit of dense
attention from the stochastic recipe, and smaller new G1/monitor values are not
improvement over F3's different loss units. Current launch-readiness items follow.

## Independent checks completed

- Ran `test_m0.py` and F4 `test_contract.py`: **27 passed, 5 GPU-only skipped**.
  This covers dense streaming/chunk equivalence, resets, the physical/glimpse mask,
  cache reuse, factorised shortcut arithmetic and sampler recursion.
- Ran all other Saccade test files: **44 passed, 1 GPU-only skipped**. Total
  independent CPU review: **71 passed, 6 GPU-only skipped** across Saccade and
  the F4 trainer contract. The two groups took 62.52 and 10.21 seconds.
- Executed the **actual pinned function** `dynamics_pretrain_loss` from
  `third_party/sources/nicklashansen__dreamer4/dreamer4/train_dynamics.py`
  (b8abafbf4da72c59b6aa09f8499ccde0d6a37fd6), not only the test's transcription.
  Same network, inputs, levels and noise, warmup and bootstrap modes. Scalar loss
  difference <= 2.98e-8; all parameter/memory gradients differ by <= 3.73e-9.
  Gradients through the memory input are nonzero; teacher-target gradients are
  detached as required. The actual reference required a four-dimensional input;
  the independent adapter supplies a singleton spatial dimension.
- Loaded the real F3 denoiser weights into the HEAD implementation and current
  implementation on CPU. Both chunked forward outputs and seeded EDM cascade
  samples are **bitwise identical** on the fixed test inputs. This verifies the
  legacy branch mechanically; it is not a replacement for the full GPU dev R0.
- Inspected the saved straight/resumed checkpoints. The failed bitwise assertion
  reflects differences <= **4.744e-18** in near-zero dense modulation parameters,
  with optimizer differences reported around 1e-13 or below; data/carry/cache/RNG/
  chooser/gaze match. Treating this as numerical drift with an explicit bounded
  tolerance is reasonable. Claude's revised preflight also checks every logged
  scientific term for exact equality. This does not excuse larger later drift.
- Read the paper and both pinned public implementations. The two reference git
  revisions match the launcher's citations. The paper's PDF Table 2 really does
  show FVD 71 -> 91 for the dense-to-time-only long-context change. That is video
  quality evidence, not a demonstrated counter-arithmetic repair in Saccade.

Numbers, input source hashes and reproducible CPU code: `CHECKS.json`, `checks.py`.

## Readiness items for Claude before launch

1. **Finish the GPU preflight, including bootstrap and 256-step chunks.** Earlier
   strict-resume attempts failed; the revised check is now progressing. At this
   review `checks.json` and `SOURCE_PINS.json` do not yet exist. Do not substitute
   the 64-step warmup timing or a smoke loss decrease for the final cost/memory
   result. The plan's current estimate is ~15 training hours plus evaluation,
   versus F3's ~11.5 hours; this is longer than an 11-hour overnight run.
2. **Smoke the new evaluation path.** The new `readout.py` correctly drops the old
   EDM trace and invalid 3/16-step shortcut sweep. It uses the native sampler for
   S1, determinants, crafting, actor interface and 4-step recursion. Its newly
   written `consequences.py` should run end to end on a small checkpoint before
   sealing: trainable readers, capture order, summary files and dense cached
   generation need runtime coverage. Reader validity must qualify interpretations.
3. **Implement the movement control promised in PLAN.md:103.** Neither current
   `consequences.py` (asleep/mining/zombie/hit + crafting) nor actor-interface
   classes nor recursion contains a movement-success measurement. The 64 replayed
   movement pairs already exist; use the native F4 sampler, not the old EDM-only
   first-evaluation machinery. Otherwise mark that control unmeasured explicitly.
4. **Retain the genuine-transition harm readings.** Natural energy-9 waking and
   asleep-ready-attack damage/waking must accompany false wakes. These can be read
   from the existing determinant populations. Prefix-20 previously reduced false
   wakes while worsening genuine attack consequences; persistence alone cannot
   define success. Keep per-count increments and feasible/infeasible crafting too.
5. **Bind comparison artifacts and final code.** Pin F3's determinant curves,
   prefix-20 curves and crafting results (and cited interface/recursion references),
   not only its checkpoint and training log. Seal after source edits and successful
   preflight. Current readout status is checkpoint-hash-bound, a good protection.

## Scientific/architectural qualifications

- `PLAN.md:93-100` assigns endpoint behavior to the objective and improved
  cross-token routing to dense layers. With both changed, these are motivating
  predictions, **not causal attribution**. Say an improvement is consistent with
  the proposed mechanism; this package cannot establish which component caused it.
- F4 replaces the **entire G1 stochastic recipe**, including the glimpse's previous
  EDM loss. Physical x-space weighting, noise/step distribution, ramp, bootstrap,
  context noise, sampler and conditioning embeddings change. The fovea encoder,
  TSP/faithful grounding and Mamba architecture stay. A basic sampler-independent
  generated-glimpse fidelity reading is useful; deleting the EDM-specific old
  instrument should not be described as having checked glimpse quality.
- Dense physical queries still cannot read glimpse keys directly. Foveal evidence
  affects physical prediction through the existing belief/memory route. This run
  tests a stronger coarse/history prediction substrate; it does not itself test
  or guarantee extra information from the fovea.
- The factorised two-group shortcut loss and adaLN conditioning are **Saccade
  adaptations** of the published objective, not the literal Dreamer 4 architecture.
  The reference uses explicit conditioning tokens; this code uses learned tables
  in its existing adaLN route. Cached/chunked parity proves the implementation
  executes consistently, not that this adaptation learns as well.
- The two groups share the bootstrap-row choice, so their *student* step codes
  are jointly fine or jointly coarse; the cascade uses a fine physical code while
  the glimpse takes coarse steps. This is an unvalidated generalization within the
  factorised adaptation, not proof of a bug or of inevitable failure. The public
  recipe also uses finest-step history during coarse-step generation. Record it
  as a limitation, and measure the conditional glimpse instead of assuming transfer.
- The new flow monitor is suitable for within-F4 checkpoint selection, but not a
  number to compare directly with the old EDM monitor. Four-step F4 versus
  3/16-step F3 evaluates the deployed packages; it is not matched sampler compute.
- ~15-hour timing in the plan is provisional until sustained measurements finish.
  Do not change frame/seed budgets opportunistically to fit the clock.

## Sources

- Dreamer 4, equations 6-8 and Table 2:
  https://arxiv.org/html/2509.24527 and local `third_party/papers/2509.24527v1.pdf`.
- Pinned PyTorch reimplementation (independently executed loss):
  https://github.com/nicklashansen/dreamer4/blob/b8abafbf4da72c59b6aa09f8499ccde0d6a37fd6/dreamer4/train_dynamics.py
- Pinned JAX reimplementation: local
  `third_party/sources/edwhu__dreamer4-jax`, 8144b940d801971f12ec5633553b95001e555949.

No claim of counter-rule success, P2 readiness, or final launch approval follows
from these mechanical checks. Recheck the final seal because this is a moving draft.
