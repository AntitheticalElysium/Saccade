# Single-write transfer · methods

[Protocol](SCOPE.md), committed as 823b2ac0 before interventions. Reference code at d803dbf3. Reuse Phase 1 intermediate caches from [the previous frozen campaign](../20261217_phase1_evidence/REPRODUCE.md) and its learned blend. No parameter learning. All interventions, including selection by clear terrain, belong to the evaluator.

For an archived return C, identify the previous clear observation B. Earlier in its actual history there must have been an observation of the previous distinct terrain and an observation of the updated terrain, both at least five steps before B. Use the latest eligible clear updated observation and last distinct previous clear one. These values were already projected by the trained writer at their original times.

Recreate B's preceding eight frames of temporal context with the recorded sensory and action tape, cached half-precision belief inputs, sensed motion, S4D over the real prefix (its results rounded to half precision for B's pass), and newly drawn fixed context noise. Initialize the place banks at the start of that short window from all then-eligible factual keys, weights and values via the normal equations. Use float64 for the inverse, FP32 for the readout multiplication. Replay subsequent eligible logged writes in order. The short window only reconstructs the temporal cache. Its newly projected writes do not replace the factual tape. These are matched inputs within this experiment, not a bit-identical replay of historical B.

At B keep the actual observation, gaze, earlier history and noise fixed. In a single place slot use (i) the reconstructed factual read, (ii) the previous distinct projected observation, (iii) the updated projected observation, (iv) the empty prior, (v) repeat (i). Capture the pending value of that same slot, retaining the first four variants. Verify exact repeats, invariant first-store value, a correct inverse and finite values. Call these four new values Vᵢ for each store.

At C hold every route fixed except the local contribution of B. Let α be the pose's actual attention in C's learned read, w the recorded write strength at B, k the B key and P the inverse precision at C. The single-slot transfer coefficient for the matching pose is

`u = α w kᵀ P k`.

The code checks that the selected pose and source slot coincide, with no duplicate source slot amongst candidates for this target. Each other donor reads another screen slot. If B has no aligned route to that output, u is zero. Roots without an aligned match cannot silently use a native exact-pose response for this test. A fresh solve for Pk checks the coefficient. Then use

`readᵢ(C) = factual_read(C) + u (Vᵢ − V_factual)`.

This is the local effect under fixed precision, write strength and later content. Centering on the reconstructed factual value cancels common reconstruction differences. The factual condition is the saved C read exactly. An unrestricted change to encoding could also change write strengths, other slots, future looks, subsequent writes, belief and temporal history. None of those are measured here.

The second comparison presents just Vᵢ at that slot to the denoiser at C. A further positive control supplies the two earlier projected observations directly at C. Evaluate the physical part of the actual frozen four-step sampler with 16 common new noise draws per site, repeated for identical frame requests. Check identical factual repeats. The fine crop for C is not an input into its already drawn physical target. Score with the original terrain reader and squared error against the real peripheral token. Earlier and newer donors also differ in possible illumination and observation quality. The intervention isolates the full vector, not an abstract terrain identity.

Resample episodes, keeping their paired sites together. Use 10,000 multinomial resamples for each panel and 3,000 for optional strata. Intervals are pointwise 95% and describe game sampling conditional on this one world model. The primary test is the full read under updated versus old at encoding. Other outcomes and subsets are controls or descriptive. The first five-case instrumentation check failed before scoring because one dimension was missing from the pending data. Restoring the singleton time axis matched the native streaming contract. The corrected smoke ran before the complete job.

Reproduction from the checkout root:

```sh
d=artifacts/experiments/20261218_association_audit
export PYTHONPATH=. JAX_PLATFORMS=cpu MAMBA_DETERMINISTIC=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
.venv/bin/python -B "$d/bridge.py" --test
.venv/bin/python -B "$d/bridge.py"
.venv/bin/python -B "$d/summary.py"
.venv/bin/python -B "$d/verify.py"
```

The first two commands need CUDA and earlier local artifacts. The last two use NumPy and the paired summaries. Verification recomputes the contrasts and intervals from the saved observations, not from a second model.
