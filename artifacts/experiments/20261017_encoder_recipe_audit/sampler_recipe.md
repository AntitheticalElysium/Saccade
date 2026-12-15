# Historical D / IC / PI recipe appendix

2026-10-17. CPU source and mmap metadata audit; no model construction, forward pass, training or simulator execution. Checkpoint/source hashes and metadata are in [historical_lineage.json](../../eda/encoder_recipe_audit_v1/historical_lineage.json); reproduction: [historical_lineage_cpu.py](historical_lineage_cpu.py).

## Exact downstream chain and budget

| Stage | Checkpoint / initialization | Updates × windows × loss positions | Context and loss |
|---|---|---:|---|
| Scratch D | `corrt_raw_teacher_s7_fmamba_di_u36000.pt`; saved `init=None`, `resume=None`, seed7 | 36,000 ×40 ×5 =7.20M | Six real frames, five causal teacher targets; D loss |
| Long D | `corrt_rawlong_teacher_s7_fmamba_di_L16b40_from36000.pt`, initialized from scratch D | 6,000 ×40 ×15 =3.60M | Sixteen real frames; six-row time table tiled to16; D loss |
| Unconditioned control D | `control_deltairis_from_corrt_rawlong_teacher_s7_fmamba_di_L16b40_from36000_u3000_b16.pt`, initialized from long D | 3,000 ×16 ×15 =0.72M | Sixteen real frames; no oracle conditioning; D loss |
| IC v3, each seed set | `ic_seed{1,2}/ic_u3000.pt`, from `paired_u0000.pt` | +3,000 ×16 ×15 =+0.72M | D loss on inferred-reassignment output + canonical chance soft CE |
| PI, each seed set | `pi_seed{1,2}/pi_u3000.pt`, independently from `paired_u0000.pt` | +3,000 ×16 ×15 =+0.72M | D loss + chance CE + edit-gate BCE + scroll CE |

D totals **45k updates /11.52M target occurrences**; each IC/PI branch totals **48k /12.24M**. `paired_u0000` adds no optimization: all145 D-parent tensors compare bitwise equal. DV16 reads its deterministic `reference()` and bypasses the new completion. Both IC/PI seed sets inherit the same trained seed7 D backbone; they are not independent scratch replications. IC and PI are separate branches, not sequential weight transfers. Stopped IC v1/v2 are not ancestors of final v3.

Fifteen positions in one window share history. Overlapping/repeated windows further duplicate transitions; these are nominal loss occurrences, not independent events. Exact sampled mob/attack exposure counts are not established. The newer patch predictor's nominal dose is10k ×128 ×2 =2.56M and uses two-frame context.

Sources: [scratch launch](../20260927_levers/lane131.sh:9), [weight initialization / sampler](../20260927_levers/tworld.py:433), [control continuation](../20261012_oracle/oracle_world.py:58), [wrapper initialization](../20261012_oracle/paired_model.py:136), [IC parent and training](../20261012_oracle/transport_ic_train.py:111), [PI parent and training](../20261015_whiteboard/pi_train.py:83).

## Architecture, interface and runtime memory

- Input/target: **81×192 frozen Raw patch tokens**, post-backbone tokens with an extra affine-free per-token LN; cached fp16, converted to float before model autocast. The historical cache pins Raw bridge2k; the encoder was frozen and equals Raw joint10k, as recorded in `teval.py`.
- Downstream width **256**, **six factorized blocks**, **82 slots/frame** (one action +81 patches). Each block uses per-frame spatial attention with **four heads**, a causal **per-screen-slot Mamba-2** scan and an MLP256→1024→256.
- Mamba settings: width256, state64, convolution4, expand1, head dimension64 (**four SSM heads**), one group; effective chunk size64. The bridge config's default chunk256 is explicitly replaced with64 in this class.
- CorrT output: soft weights over self, four grid-neighbor copies and a generated192-D token, plus frame/action and target-tile movement gates; final affine-free per-token LN. It is a soft copy/generate scaffold, not an unconstrained decoder.
- **No persistent Mamba cache between calls:** `Factored.forward` invokes `self.mix(per_position)` without carry; `FunctionalMamba2.scan` initializes zero carry. Every imagination step rescans a recent window. Cached Raw features on disk are unrelated to recurrent carry.
- DV16's quoted D0.711 result starts with **eight observed frames** and subsequently uses at most **15 recent real/generated frames**, plus an unused zero future placeholder in each call. D uses one deterministic prediction; IC/PI use four sampled trajectories. This differs from the new two-frame PatchPredictor.

Sources: [Raw cache interface](../20260921_readout_ladder/spatial.py:131), [width and base world](../20260921_readout_ladder/spatial.py:107), [factorized block](../20260927_levers/tworld.py:151), [six blocks and chunk override](../20260927_levers/tworld.py:241), [CorrT output](../20260927_levers/tworld.py:326), [zero-initialized carry](../../../d4mj/mamba_recurrence.py:77), [DV16 context](../20261015_whiteboard/dv16.py:35), [DV16 repeated scans](../20261015_whiteboard/dv16.py:93), [bridge-versus-joint encoder note](../20260927_levers/teval.py:55).

## Optimizer, precision and cell weighting

All stages use the bridge-config **phase AdamW**: LR **1e-4**, linear **1,000-step warmup**, then constant LR; betas **(.9,.999)**, epsilon **1e-8**, weight decay **.01** except parameters carrying upstream no-decay annotations. Ordinary vectors/biases decay under this legacy phase policy. Global gradient-norm clip **1.0** covers all trainable world parameters. Each weight-only stage/adaptation starts fresh optimizer and warmup; resuming a serialized stage restores its optimizer/order state.

The bridge runtime pins **bf16 model autocast**; D error is explicitly float32. Scratch D's launch exports `TRITON_F32_DEFAULT=ieee`. Its source does not explicitly pin TF32 flags, so do not infer those flags from the later direct/IC/PI `BASE.settings()` helper, which does disable TF32 and asserts IEEE. This numerical caveat does not change the established update/target counts.

D's exact objective over all **81 tokens ×192 features**, all adjacent positions:

`mean(error²) +0.1 mean(abs(error)) +0.01 mean_over_batch,time(max_over_token,feature(error²))`.

The last term concentrates additional pressure on each frame's largest element. There is no semantic event weighting, event head, generated-token auxiliary loss or recursive/self-fed loss in this exact D chain. IC applies this D objective after its inferred MAP swaps and adds proposal CE weight1 over map cells (player excluded). PI adds gate BCE and scroll CE by unweighted summation. The energy-score control scores35 interior cells, but **IC/PI's D term scores all81**; do not transfer the ES scoring restriction to them.

Sources: [saved recipe config](../../../artifacts/lewm_m4_canonical/raw/bridge/step-002000.pt), [AdamW grouping](../../../d4mj/train.py:42), [phase optimizer/schedule](../../../d4mj/train.py:707), [clip implementation](../../../d4mj/train.py:64), [autocast](../../../d4mj/train.py:576), [D loss](../20260927_levers/tworld.py:370), [IC loss](../20261012_oracle/transport_ic_train.py:223), [PI loss](../20261015_whiteboard/pi_train.py:47), [IEEE launch environment](../20260927_levers/lib.sh:9), [later numerical settings](../20261012_oracle/direct_train.py:33).

## Sampling and source selection

| Stage | Actual sampling recipe | Selection implications |
|---|---|---|
| Scratch D | Uniform with replacement over22,528 main six-frame rows (2,048 main rows held out) +8,071 appended terminal-ending rows | **26.3767% terminal-row probability**; no brightness or mob-event filter |
| Long D | Raw64-frame ledger:12,288 main +7,501 terminal rows; Bernoulli terminal branch26.3767% forces start48, else a random main row and start0..48 | Explicit end-aligned death oversampling; no brightness filter |
| Control D's last3k | Same branch/start rule, restricted to9,687 main +7,446 replay-valid terminal rows | Source/replay availability selection described below |
| IC / PI | Uniform eligible `(pool_row,start)` ledger:367,619 of969,661 L16 candidates,12,439 of19,789 pool rows,6,109 of7,755 TRAIN episodes | First-frame map maxRGBq75≥150. All17 actions retained; no extra terminal branch. Later frames only81.77% satisfy the same brightness rule |
| New JointSampler | Uniform over eligible TRAIN native windows (length-weighted episode selection then uniform start), four frames | No bright-view gate or explicit terminal-ending branch |

IC/PI eligible windows contain47,243 expert-v1 entries and320,376 support-v2 entries. **33.49%** carry terminal-row metadata inherited from the long ledger; this is not a count of terminal transitions. The manifest's5,514,285 target positions/518,820 unique factual transitions describe the entire eligible ledger, not the actual48k sampled windows in an adaptation.

`layouts_valid` is **not a learned-reader validity mask or a threshold on semantic labels**. `build.py` first selects episode IDs beginning `support-v2` because those episodes can be exactly replayed; expert-v1 rows cannot. It computes simulator mob layouts, then marks a row valid iff its segment has64 frames. Six sampled valid rows receive RGB/token consistency checks. Thus the last3k control uses a **simulator-replay-availability / source-cohort filter**, not a mob-presence, attack or outcome-success filter. Exact layouts are loaded but the control sets `world.delta=None`, so labels do not condition the model or its gradient. The available-layout selection still changes the data cohort and must be disclosed.

Sources: [six-frame pool construction](../20260921_readout_ladder/spatial.py:144), [short/long training sampler](../20260927_levers/tworld.py:440), [long mixture](../20260927_levers/tworld.py:487), [layout validity origin](../20261012_oracle/build.py:104), [control selection and unused conditioning](../20261012_oracle/oracle_world.py:65), [bright ledger construction](../20261012_oracle/direct_data.py:207), [bright manifest](../../eda/oracle_v1/direct_generator/data/manifest.json), [JointSampler](../../../d4mj/data.py:804).
