# One read inside Mamba • feasibility and entry review

18 December 2026, frozen AP1 world 1 checkpoint 10. [Question and scope](PLAN.md) · [Additional test](STRESS.md) · [Previous world and consumer audit](../20261218_request_audit/RESULTS.md)

**Test a block after mixer 3, with an independent transition index and a path back to the actual observations.** The block can affect later recurrent state without serializing a whole chunk. Its own next query cannot see the previous answer directly. One key per transition makes sense. The full AP1 input embedding is an expensive choice for a persistent summary if reconstructed literally, and a fragile sole source of detail.

## What was checked on the actual stack

[scan.py](scan.py) uses an untrained residual hook between mixers 3 and 4 on AP1's six frozen Mamba-3 layers, on 64 acquired frames spanning a death in world 0. An independent archive of prepared real sensory embeddings provides keys. Diagnostic values combine the pre-action sensory embedding, action token and next percept token with its incoming outcome. The hook concatenates layer-3 and original percept-token states for the request. It uses one softmax head with a null and a scalar tanh gate. This is a structural check only. The hook is deliberately not the planned trained mixed-head reader.

A single read per percept with fixed independent evidence has the dependency order

```text
percept + preceding outcome, then action  →  lower recurrent stack
                                                 ↓
                            query at percept tokens + earlier transitions only
                                                 ↓
                                         upper recurrent stack
                                                 ↓
                                      predicted belief and heads
```

The diagnostic masks a completed transition by **the timestamp of its final observation**. With an observation cutoff of t−5, (i, i+1) is complete for use when i+1 ≤ t−5. There is no transition from the terminal body to the next life. This check uses a conservative cutoff throughout. Terminal flushing and cross-world isolation require separate integration checks. The chunk begins at zero recurrent state 48 frames before the reset. This is not a full-life replay.

[Measured on CUDA](scan.json)

- Gate at zero reproduced native output and all final carry tensors exactly on the same computation schedule. For a scalar eight steps after a single read, only the gate got a gradient at zero. With the gate open gradients reached Q, K and V. Zeroing both the gate and the residual projection would prevent this startup.
- Changing all too-new transitions had maximum effect 0 at the query. Changing the outgoing command and everything after it had maximum effect 0 through that percept token. The former intervention did affect later eligible outputs.
- With gate parameter 0.35, one read and then no more reads, later outputs changed in the streaming computation (RMS 0.00511 up to reset). In the chunked computation an effect remained 35 steps later. It vanished exactly on reset. This demonstrates a carry path, not retention of a useful fact.
- Logging the actual queries under the same trajectory with and without the pulse gave a maximum difference of 0. Lower mixers never receive upper-stack state. Action or gaze changes can still provide a feedback loop outside the stack. A second, higher read can use the first answer while retaining parallelism, if a later task requires it.
- Whole chunk vs streaming output relative L2 difference was 0.561% native and 0.595% with the hook. At width 16 it was 0.611% and 0.616%. The final recurrent SSM tensor differed by 1.49% native and 2.23% with the hook for one-step streaming. Numerical parity across schedules is incomplete. This comparison does not prove production precision, training parity or runtime.

## What can be recovered from a known earlier visit?

Give the diagnostic the earlier transition selected by the [strict previous-life opportunity audit](../20261218_request_audit/laws.json). Ask how much the food or drink counter **actually increased** on that occasion. Thirteen of 752 displayed increases were clipped but still uniquely identified the yield among compatible laws. The action is DO in all supplied source transitions. Neither a successful search nor knowing which counter to inspect is required. Fit worlds 0–95 and test 216–311 are disjoint. Among the 48 variable test worlds, 752 opportunities refer to 593 distinct earlier transitions.

The [first check](availability.json) uses 4,006 nonterminal variable-law events, separate least-squares classifiers per event type and fixed regularization. Reading the increment directly from concatenated pre/post full inputs got 21.8%, 22.3% when also given reward and termination. The event-mode reference got 25.9%. Decoding individual digits with a shared classifier across pre/post and subtracting gave 45.1% full, 58.8% sensory, 100% with the exact periphery counter token supplied. Direct increment classification was itself difficult, even with the correct individual counter tokens (50.7%). This led to the following stronger check.

[More examples, no token location supplied](stress.json) • two independent digit outputs trained together on every fifth pre-action frame in the original training worlds (96,000 frames). Decode before and after separately, then subtract. No transition or counter location is hand-selected inside the representation. The scorer selects the appropriate digit output using the known event type.

| Input to the probe, per frame | Linear | Nonlinear (2 fits) | 95% interval | Distinct sources, nonlinear |
|---|---:|---:|---:|---:|
| AP1 percept embedding, including S4D | 42.95% | 73.60% | 69.92–77.30% | 73.78% |
| Same sensory projection before adding S4D | 57.45% | 88.23% | 85.69–90.67% | 88.87% |
| All 81 periphery tokens, flattened | 100% | 100% | 100–100% | 100% |

The nonlinear probes have one 128-unit GELU hidden layer and two ten-class outputs. Intervals use 10,000 paired resamples of the 48 variable worlds. Reused sources retain their opportunity weight. The stress check follows the first result. No weights of the agent were optimized. The representation widths differ, so decoder parameter counts also differ. This is accessibility at the present checkpoint under supervised probes, not an information-theoretic upper bound, a retrieval score, or a prediction for a jointly trained model. Raw periphery performance concerns these counters only.

## How expensive is re-encoding?

[features.py](features.py) • [timing samples](timing.json). RTX 3060 Laptop GPU. One stream, 5,000 already acquired token sets on device, BF16 autocast, synchronized median forward time after warmup.

| Computation | Median |
|---|---:|
| Bare 6,569→256 projection on a prepared tensor | 1.82 ms |
| Sensory path including sharp fusion, placement, mask and projection | 5.31 ms |
| Full input replay from tokens including native S4D scan and record projection, tiles of 128 | 764.61 ms |
| Plain dense attention alone, 4 × 64-wide heads, 64 queries × 5,000 keys | 0.064 ms |

These are different operations. The last row excludes key/value projections, stick-breaking, causal masks, archive management and backward. The two history paths differ in tiling. Full replay is the cost of the straightforward implementation, not a lower bound. The S4D state at each observation is 81 × 1,024 FP32 values. Caching all those raw states for 5,000 steps would take 1.54 GiB per stream. They are deterministic for a fixed sensory tape. The recurrent record is useful **live**, while the independent sensory path is cheaper to rebuild for the archive. No complete training-time estimate follows.

## Implications

- Keep one transition index linking two observations. Store the action and its actual consequence separately. Do not materialize duplicate images. Use a compact learned key for discovery. Give a value path access to the underlying detail, initially with the **same** retrieval weights. Whether a second attention stage is useful is open.
- The world, Mamba and eye can share raw evidence while using different requests. Keep the world reader fixed across a causal Mamba lesion within an evaluation. Hold the gaze tape and downstream caches fixed to isolate retention. At test, allow one recall, deny later access and compare transferring only the upper carry vs restoring it. Score before the new observation gives the answer away.
- If only one model is trained, paired within-model interventions support use and retention claims. They cannot establish the advantage of this training recipe over continuing without memory. The three global yields still admit a small persistent summary.
- Never feed the current command into the query used to choose it. If a historical state is ever stored, a lower-layer state before the read could be computed in parallel within the chunk. A corrected top-layer state used as a key introduces a dependency across time.

## Relation to prior work

[Zamba](https://arxiv.org/pdf/2405.16712#page=4) supplies the residual-stream and original-input precedent. [Flamingo](https://openreview.net/pdf?id=EbMuimAbPbs#page=9) supports zero-gated insertion. [Memorizing Transformers](https://arxiv.org/pdf/2203.08913#page=8) shows adaptation to new external memory. None determines the best read depth or step count here. [HCAM](https://proceedings.neurips.cc/paper_files/paper/2021/file/ed519dacc89b2bead3f453b0b05a4a8b-Paper.pdf#page=4) preserves step-level detail behind a coarse routing stage. [MERLIN](https://arxiv.org/pdf/1803.10760#page=29) feeds earlier recalls into its next recurrent step. The proposed single insertion has a different dependency structure.

## Reproduction

Existing AP1 checkpoint, Phase 2 tapes and the earlier lab audit's logged counter arrays are required to recompute features. Benchmarks are hardware specific. The NPZ predictions let both diagnostic reports be regenerated without a GPU or model weights.

```sh
u=artifacts/experiments/20261218_midread_review
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MAMBA_DETERMINISTIC=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$u/run"
.venv/bin/python "$u/features.py"
.venv/bin/python "$u/probe.py"
.venv/bin/python "$u/stress.py"
.venv/bin/python "$u/scan.py"
```

For scores from stored predictions use `probe.py --report` and `stress.py --report` (the latter imports torch).
