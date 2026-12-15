# Independent R58 BatchNorm and projector investigation

2026-10-16. Frozen seed-1 MoP-SIG checkpoint at update 10,000. CPU only. No world, encoder or projector optimization; no production checkpoint, reader, evaluation, launcher, NOTEBOOK or WHITEBOARD edits. Only isolated diagnostic readers were fitted. No diagnosis FIT or TEST moments were installed into any BN normalization.

```mermaid
flowchart LR
    T[Backbone patch tokens: strong mob signal] --> W1[Linear 192 to 2048]
    W1 --> B[Saved BN: invertible affine map]
    B --> G[GELU: wide hidden state still strongly decodable]
    G --> W2[Learned linear compression to 192]
    W2 --> D[Deployed state: poor zombie linear decoding]
    TR[TRAIN-only pooled moments: little change] --> B
    SH[Earlier, brighter diagnosis; less sleep; different policy] --> B
    SH --> D
    E[Early/brightness TRAIN statistics: partial gain, cow trade-off] --> B
```

## Findings and interpretation

1. **This is not principally a stale-BN-buffer problem.** Fresh pooled TRAIN moments match the saved moments well and barely change zombie AP. The learned nonlinear projector plus final compression makes useful backbone information much less accessible to a linear reader. The distortion is strongly sensitive to appearance and the population against which BN was trained. These are interacting effects, not mutually exclusive explanations.
2. **The input distribution shift is real and broader than rare mobs.** Diagnosis frames are much earlier, brighter, less often sleeping, have different resource distributions, and come from a different collector policy. Removing all diagnostic mob cells leaves the map-feature mean shift essentially intact. Exact TRAIN mob prevalence is unavailable and is not guessed.
3. **Training-only normalization can partly recover zombie decoding, but no general calibration repair was established.** Ordinary global recalibration does almost nothing. Early-TRAIN and brightness-conditioned TRAIN moments help zombies, hurt cows, and do not recover the backbone. These variants were predefined and all reported; the TEST improvements do not establish a deployable selection rule.
4. **Hidden LayerNorm is a sensible small architectural control for a future matched run.** It would use the same normalization function in training and evaluation without population buffers. It does not by itself guarantee that the final nonlinear/projected state preserves useful linear directions.

The seed-1 Stage 2 verdict remains **not supported for this deployed MoP-SIG interface and predictor**. The investigation strengthens the reason not to interpret that verdict as failed backbone learning or absent decision information. It provides no new positive decision/control result, and does not explain Raw's simultaneous primary-metric floor.

## Checkpoint, panel and data boundaries

- Checkpoint: `artifacts/eda/spatial_encoder_v1/stage2_mop_sig_s1/step-010000.pt`.
- SHA256: `6ba06f531c41b06d8aa2692fdf75419519961c60572c841055a2369cd8002279`.
- TRAIN calibration: the first **eight** exact `JointSampler` draws with seed `20260732`, B128/T4, **4096 frames / 331,776 patches**. Corpus manifest digests and exact episode IDs/starts are saved. Only episodes whose stored split is TRAIN are eligible. Mapped shards were not fully rehashed again.
- Diagnosis: R58 corrected episode-disjoint split. First 120 FIT roots from 71 episodes, all 113 TEST roots from 40 other episodes. Each root supplies the context-end frame and factual-future steps 4/8/12/16: **600 FIT / 565 TEST frames**, **37,800 / 35,595 map cells**. FIT has 106 zombie and 320 cow positives; TEST has 158 zombie positives across 27 episodes and 283 cow positives across 32 episodes.
- This is a bounded localization panel, not a rerun of full Tier A/Tier B. In particular, it uses the factual future only and a smaller fitting budget. Its saved-BN AP .480 must not replace the official full-panel .620.
- All encoder extraction is CPU FP32, evaluation mode. Main state probes round-trip through FP16 as the official Tier A does; a separate FP32 check rules out storage precision as the cause here.
- Main probes use the same trace-relative ridge, fitted on diagnosis FIT only. Three-fold episode-grouped FIT CV selects lambda; TEST only reports outcomes. The initial grid 1e-6..1e-1 was extended to zero after FIT CV reached the boundary. The conclusion was unchanged. Per-feature standardization is also FIT-only and does not solve the zombie deficit.
- All replacement BN statistics and brightness-bin boundaries are computed exclusively from TRAIN. Diagnosis moment summaries are analysis-only and never used to transform features. Reader fitting/regularization on the designated diagnosis FIT split is separate from BN calibration.

## 1. Where the decodability goes

### Ordinary BN-buffer replacement does not repair it

On the frozen checkpoint, pooled TRAIN BN input means differ from saved means by only **0.0211 running standard deviations** on average; the mean std ratio is **1.0012**. The diagnostic TEST gap is **0.2353**, with std ratio **0.9419**. This reproduces a domain-dependent mismatch while arguing against a large global staleness problem.

| Final 192-dimensional state | Zombie AP, fixed lambda .01 | Zombie AP, FIT-CV lambda | Cow AP, FIT-CV lambda |
|---|---:|---:|---:|
| Backbone + Raw-style LN reference | .983 | .993 | .980 |
| Original saved BN/projector | .480 | .487 | .875 |
| Fresh pooled TRAIN BN moments | .477 | .498 | .875 |
| TRAIN mean replacement only | .478 | .495 | .874 |
| TRAIN variance replacement only | .479 | .490 | .876 |
| Eight EMA updates on TRAIN, frozen weights | .481 | .495 | .875 |
| Early TRAIN frames, episode index <=128 | .542 | .654 | .837 |
| TRAIN brightness-conditioned moments | .520 | .701 | .844 |
| TRAIN map/HUD-specific moments | .427 | .370 | .849 |

The last three are deliberately changed normalization functions, not estimates of what the original running buffers should have been. Additional expert-only, support-only and late-TRAIN controls are preserved in `calibration.json`; none recovers backbone-level zombie AP. Inference weights and all original buffers remain unchanged.

Paired 500-draw episode bootstrap, AP differences versus saved BN using the same FIT-selected readers:

| Normalization | Zombie AP difference, 95% interval | Cow AP difference, 95% interval |
|---|---:|---:|
| Pooled TRAIN | [-.002, +.023] | [-.002, +.001] |
| Early TRAIN | [+.020, +.296] | [-.091, -.005] |
| Brightness-conditioned TRAIN | [+.039, +.353] | [-.063, -.009] |

These intervals concern this one checkpoint and diagnostic panel, not training-seed robustness. Saved zombie AP itself has a wide episode interval [.249,.778]. Normalization variants were not selected by TEST. In fact, zombie FIT-CV AP slightly prefers the saved interface (.638) over early (.623) and brightness-conditioned (.620), despite their better TEST AP. Therefore the result is evidence of partial recoverability under predefined TRAIN-only transforms, not a validated rule for choosing a repair.

### The nonlinear expansion still contains the signal before final compression

Weight checks find no collapsed BN channels or singular first layer:

| Map | Rank | Condition number |
|---|---:|---:|
| First linear, 2048×192 | 192 | 1.865 |
| First linear folded with saved BN affine | 192 | 1.899 |
| Final linear, 192×2048 | 192 | 2.595 |
| Complete projector with GELU bypassed, 192×192 | 192 | 1544.9 |

All BN scales are nonzero; gamma is .9935–1.0190, not near channel deletion. BN at evaluation is an invertible affine transform in hidden space. The first affine expansion and BN cannot by themselves erase their 192-dimensional input in exact arithmetic. The rectangular final layer can discard hidden directions despite having full row rank.

A separate stage-localization probe uses the **same 16,000 sampled FIT cells** for each stage, with an inner episode-held-out FIT partition selecting lambda:

| Actual saved-statistic feature stage | Dimensions | Zombie AP | Cow AP |
|---|---:|---:|---:|
| After GELU, before final linear | 2048 | .995 | .976 |
| Same hidden state, FIT-PCA projection | 192 | .873 | .937 |
| Actual final projected state | 192 | .509 | .869 |

The wide reader has greater capacity, so it is a localization control rather than a fair encoder ranking. The PCA control retains 99.53% of FIT variance and has the same 192 input dimensions as the deployed state, but is not a trained world state. It indicates that the particular learned compression is worse for these linear readings than another 192-dimensional projection; it does not establish an optimal representation.

Bypassing GELU while keeping the saved BN and both learned linear layers yields zombie AP **.994** and cow AP **.980** with FIT-CV ridge on the main panel. At fixed lambda .01 its zombie AP is only .734: affine conditioning also matters. Crucially, the *actual* nonlinear deployed state remains at approximately .487 even with ridge selection extended through zero. FP32 versus FP16 final-state AP is **.48696 versus .48673**; quantization is not the explanation.

Together these controls localize the difficulty to **nonlinear feature warping followed by the learned compression**, influenced by normalization context. They do not show that GELU alone erased mob information: the 2048-dimensional post-GELU state still decodes it extremely well. Nor do they prove irrecoverable loss in the final state. One bounded nonlinear reader (192→128→2, inner-FIT epoch selection, 16k cells with 52 zombie positives) failed to recover it: zombie AP .230. That negative is preserved; one small reader is not an information-theoretic impossibility test.

## 2. What differs between TRAIN and diagnosis

The collector provenance is materially different. Diagnosis `20260926_diagnosis/futures.py` imports `collect_broad_forks.load_policy`, which loads legacy BC checkpoints `stage_a_terminalfix/phase1a.pt` and `stage_a_s76_terminal_only/direct-attention.2.pt`. The canonical support v2 archive was collected using a recurrent PPO expert with epsilon .1/.25/.5/1.0, plus a separate expert archive. The diagnosis docstring saying it is the policy that produced the support corpus is misleading for the corpus now used by R56/R58.

Training's sampler is uniform over eligible windows, not episodes. Diagnosis stops collection at 320 steps, takes roots every 20 from step 8, requires 16 future factual steps, and replays factual actions for alternative-key futures. Its sampling, progression, survival and policy distribution all differ.

The bounded actual sample gives:

| Observable | TRAIN | Diagnosis FIT | Diagnosis TEST |
|---|---:|---:|---:|
| Mean episode frame index | 528.4 | 93.2 | 79.2 |
| Mean source-derived light | .659 | .774 | .817 |
| Night fraction, light <.5 | 33.4% | 20.8% | 15.0% |
| Mean map luminance | .342 | .378 | .396 |
| Renderer sleep RGB signature | 19.0% | 6.7% | 3.2% |
| Mean shown drink | 4.39 | 6.34 | 6.75 |
| Mean shown energy | 6.76 | 7.52 | 7.25 |

TRAIN has no exact simulator-state sidecar for mobs, tiles, sleep or light. Light is source-derived from episode index and the default light clock, matching stored diagnostic light within 2.44e-4. HUD values are exact matches to native renderer PNG templates, with no fitting and zero disagreements on diagnosis. The sleep RGB signature has one disagreement among 1165 diagnostic frames; diagnostic exact TEST sleep frequency is **3.36%**, versus the signature's 3.19%. TRAIN sleep is therefore reported as a signature estimate, not an exact label.

Progression explains much of the clock difference but not the whole appearance/state difference. Reweighting TRAIN's <=304-step frames by the diagnostic TEST's episode-age bins gives mean light **.811**, close to TEST **.817**. Yet map luminance remains **.370 versus .396**, sleep signature **13.7% versus 3.2%**, and energy **8.09 versus 7.25**. This is descriptive reweighting using diagnosis metadata only for analysis; it was **not** used to fit a normalization or reader.

The current source mixture and distinct policies establish a policy-distribution difference, but do not establish a causal fraction attributable to policy. Camera estimates in the distribution artifact are image heuristics with different temporal spacing (TRAIN adjacent frames, diagnosis four-step gaps); they cannot support a quantitative camera-motion comparison and are not used to draw a conclusion.

### The shift is not concentrated in mob pixels; the decoding errors are concentrated in appearance

For TEST map features the mean gap to the TRAIN-map mean is **.262 running-std units**; removing every exact mob-bearing diagnostic map cell changes it to **.266**. Thus those diagnostic mob cells do not explain the global map mean shift. Exact cross-domain mob-prevalence comparison remains unknown because TRAIN lacks those labels.

For the deployed state's FIT-CV zombie reader:

- Overall AP **.487**, awake-only AP **.777**; night-only AP **.383**.
- At the FIT-derived rate threshold, **312/366 false positives (85.2%)** occur in the **19 sleeping frames**, only 3.36% of TEST frames.
- False-positive rate is **26.1%** among sleeping negative map cells versus **0.158%** among awake negatives.
- There are only two true-positive zombie cells in sleeping frames, so a claim about sleep-positive recall would be poorly supported. The well-supported observation is the large negative-cell false-positive burden.
- With brightness-conditioned TRAIN statistics, sleeping false positives fall from312 to133, but remain substantial; cow performance worsens.

This is concrete evidence of an appearance/readout confound, especially sleep rendering, not merely an abstract population-mean mismatch. It does not prove that sleep alone caused the learned compression or that lighting is the only remaining issue.

## 3. What legitimate recalibration can claim

Pooled TRAIN recalibration, a short frozen-weight EMA refresh, and mean-only/variance-only updates are valid training-only procedures and were tested without changing a checkpoint. They provide no substantial recovery here. This distinguishes the current finding from a straightforward stale-buffer implementation bug.

The early-TRAIN calibration uses only TRAIN frames with episode index <=128. The brightness-conditioned calibration derives three bins and their statistics entirely from TRAIN; at inference it chooses a fixed bin using only the current frame's mean map RGB intensity. It never pools diagnostic frames or uses future/test population statistics. These are legitimate predefined inference transforms for a diagnostic, but they change the representation function, introduce trade-offs and are not established fixes for the already trained predictor.

Do **not** install these calibrations into Stage 2 based on this TEST panel. They have not shown joint recovery of zombie/cow information, a validated selection rule, or a gain in B1/B3. Changing BN before GELU changes state coordinates nonlinearly; a reader refitted to real transformed states does not establish that the existing frozen world predicts those states correctly. No full world reevaluation was launched.

Claude's .4536→.7801 batch-statistic diagnostic is informative but answers a different question. `bn_check_10k.py` normalizes each entire root/future sequence (up to17 correlated frames×81 patches), separately for FIT and TEST. Training uses128 independent four-frame windows×81. That changes cohort, temporal information and the function applied to a frame, using its future sequence. It is not a frozen training-only calibration repair and does not isolate stale EMA from cohort effects. The copied BN buffers update in `.train()` despite the script's “no update” wording, but the original checkpoint is unaffected.

Its .4536 baseline also differs from full Tier A .6195 because it uses the first120 FIT roots, no400k cell cap, and FP32 rather than FP16 storage. Comparisons should remain within each matched protocol.

## 4. LayerNorm as a future control

The narrow control is **Linear192→2048→LayerNorm2048→GELU→Linear192**, trained from scratch under the same data, objectives, seed protocol, predictor and budget as a BN arm. This changes one normalization boundary; it is not a major architecture redesign. It uses the same per-token normalization in training and evaluation and removes running-statistic dependence and cross-frame batch coupling.

This is **not** a recommendation to replace BN in the existing checkpoint at inference. LN normalizes across hidden channels within a token, removes token mean/scale, and changes optimization and representable amplitudes. It may improve appearance robustness or discard useful magnitudes. Keeping LN before GELU and retaining the final unrestricted linear layer also differs from forcing a final LN on the anti-collapse output. The control tests an architectural trade-off, not a proven fix. The final compression may still be the weak point even with LN.

Raw's extra LN avoids this particular saved-population-statistic mismatch; it does not make Raw generally immune to distribution shift.

## Implementation defects versus effects and trade-offs

**Confirmed implementation defects:** no BN load/mode/stale-buffer bug established. All scales and variances are valid; the saved statistics match TRAIN; state dictionaries are unchanged. The collector-provenance wording is wrong for current support v2, and the batch-statistic diagnostic's “no update” description is inaccurate for its private copy. Neither is a production checkpoint-corruption bug.

**Confirmed distribution effects:** progression, lighting, sleep, HUD and collector distributions differ; diagnostic non-mob features retain the mean shift; saved-interface zombie false positives concentrate in sleeping appearances. TRAIN-only distribution-conditioned moments change decodability.

**Architectural/readout effects:** the actual final nonlinear projector is a worse linear substrate than its backbone and its own wider hidden state; extending ridge toward OLS and removing FP16 storage do not close the gap. LN removes a specific train/eval population dependency, with different representational trade-offs.

**Stage 2:** preserve its measured negative primary result and the simultaneous predictor floor. The result concerns this projected interface plus its trained predictor. It does not support rejecting the Spatial backbone or patch-level representation learning. B2/B4 interpretation should retain the unequal decoded-real mob-reader quality. B1 health readers are already strong (R58 .983/.985), so the primary attack-recall floor cannot be assigned solely to the zombie reader. No calibration or architectural control here establishes a successful world.

## Reproduction and evidence

Run with `CUDA_VISIBLE_DEVICES='' EVAL_DEVICE=cpu` and the recorded OMP/MKL thread caps. The entire backbone extraction was one bounded pass; subsequent tests consume the isolated token cache.

- [calibration_cpu.py](calibration_cpu.py), [calibration.json](../../eda/spatial_bn_audit_v1/calibration.json): TRAIN-only moment variants and primary readers.
- [distribution_cpu.py](distribution_cpu.py), [distribution.json](../../eda/spatial_bn_audit_v1/distribution.json): native sampling, source-derived light, renderer templates and pixel summaries.
- [projector_weights_cpu.py](projector_weights_cpu.py), [projector_weights.json](../../eda/spatial_bn_audit_v1/projector_weights.json): layer/BN conditioning and hashes.
- [stages_cpu.py](stages_cpu.py), [stages.json](../../eda/spatial_bn_audit_v1/stages.json): hidden/final probes and preserved nonlinear-reader negative.
- [conditioning_cpu.py](conditioning_cpu.py), [conditioning.json](../../eda/spatial_bn_audit_v1/conditioning.json): lower ridge boundary and FP32/FP16 checks.
- [sensitivity_cpu.py](sensitivity_cpu.py), [sensitivity.json](../../eda/spatial_bn_audit_v1/sensitivity.json): subgroups and paired episode bootstrap.
- [false_positives_cpu.py](false_positives_cpu.py), [false_positives.json](../../eda/spatial_bn_audit_v1/false_positives.json): fixed-reader error breakdown.
- Original source boundaries: `d4mj/lewm.py:13–20,56–66`; `d4mj/data.py:805–835`; `spatial_encoder.py:154–170`; `spatial_eval_v2.py:94–120`; `bn_check_10k.py:25–38`; `bn_check_train_10k.py:25–34`; diagnosis `futures.py:39,69–119`; `artifacts/eda/collect_broad_forks.py:63–101`; `artifacts/collect_support.py:44–83`; `artifacts/collect_support_v2.py:163–201`.
