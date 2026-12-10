# Grounding-loss follow-up: what is established, and what is not

2026-10-31. Six fixed-budget full-M0 continuations plus frozen-checkpoint diagnostics. No canonical model changes, no full P1 run, no production recipe selected. Protocol and amendments: [PLAN.md](PLAN.md). Primary arrays: [summary.json](summary.json); closed identities: [manifest.json](manifest.json). Figure: [diagnosis.pdf](diagnosis.pdf).

## Findings

1. The peripheral noise difference is real and is already present at the first saved checkpoint. At 32 input-selected dev states (16 naturally bright, 16 dark), eight independent renderer keys change no physical world fields. All unmodified replays match the saved pixels exactly; bright frames and night HUD pixels are invariant to these keys. At checkpoint 10, mean map-token noise variance is 0.007207 in original P1 versus 0.048213 in P1-F: 6.69x in variance, about 2.59x in RMS. This measures fresh sensory static, not uncertainty about which physical event happens next.

2. The short factorial comparison identifies TSP as the route controlling most of this local peripheral sensitivity. Changing reconstruction alone has a much smaller effect. This is actual joint learning: perception, Mamba, denoiser, heads and harmoniser all train. It is not a frozen-token decoder refit.

3. The user's hybrid has a useful measured effect: beta-weighted TSP plus faithful reconstruction reduces peripheral noise by 13.8% and nighttime high-noise latent denoising loss by 22.4%, against the unchanged faithful continuation. The tested real-crop counters remain correctly decoded and supported. But generated movement does not improve, and the large gaze dependence persists. This is a candidate for reducing nuisance, not a demonstrated cure for imagination.

4. Objective strength matters too. Increasing MSE TSP strength at an initially matched total gradient norm reduces noise by 5.6%. It does not reproduce all of the NLL/beta pattern. Because the match is only initial, it does not precisely partition strength versus weighting. Both mechanisms remain relevant; a blanket claim that faithful inherently forces noise encoding is too strong.

5. The tests do not identify the whole historical cause of P1-F's regression. The continuations start at one P1-F checkpoint with its existing representation and Adam moments, use shorter chunks, and cannot stand in for matched training from initialization. Guidance and loss changed together in the historical P1/P1-F comparison.

## Matched learning contract

All arms start at P1-F checkpoint 5 (`b8f39b10...10da60ea`), including Adam moments, Mamba carry, prefix beliefs, data-stream state and Torch RNG. All use the same guided fixations, 16 streams x 64 new frames, 256 updates, 262,144 frames (1.024% of P1), continued production LR schedule and global all-parameter clipping. The eight-frame prefix is context only. All G1, change, TSP, reconstruction, reward, continuation and detached scale losses remain. Each unchanged-MM wrapper check equals canonical P1 losses and all 217 parameter gradients exactly. All six batch/RNG-sequence hashes agree.

For every arm, scales are fitted by the same faithful detached-mean/detached-lighting NLL. Only the mean teachers change. Therefore NN is NOT the full historical original-NLL recipe, which also trained lighting through scale. Loss units and gradient strength differ; those are measured rather than assumed canceled by Adam.

The beta analogue is `stopgrad(exp(clamped_log_scale)) * discretized_logistic_NLL` for TSP, faithful MSE for reconstruction. This follows the earlier decoder-refit convention. The published beta=.5 formulation is Gaussian variance^.5; our logistic-scale analogue omits the fixed pi/sqrt(3) conversion factor, which DOES affect multi-objective dose. The scale teacher remains faithful, so its variance-gradient rule is not the paper's complete beta-NLL objective.

## Fixed-budget endpoints

The next table uses the operational GPU bf16 path. G1 is weighted map denoising MSE at sigma=5, given real prefixes and a noised target, not pure generation. Each model's encoder defines its own targets: lower G1 can mean an easier target representation, not better physical prediction.

| TSP mean / reconstruction mean | Night sensor variance | Change vs MM | Bright G1 | Dark G1 | Generated movement functional |
|---|---:|---:|---:|---:|---:|
| MSE / MSE (faithful control) | 0.046305 | +0.0% | 0.02108 | 0.09500 | 0.8273 |
| NLL / MSE | 0.038960 | -15.9% | 0.02299 | 0.08001 | 0.8212 |
| MSE / NLL | 0.045591 | -1.5% | 0.02080 | 0.08695 | 0.8239 |
| NLL / NLL | 0.039070 | -15.6% | 0.02286 | 0.08013 | 0.8206 |
| beta-weighted NLL / MSE | 0.039922 | -13.8% | 0.02026 | 0.07371 | 0.8230 |
| stronger MSE / MSE (diagnostic) | 0.043697 | -5.6% | 0.02310 | 0.09035 | 0.8224 |

Movement is a normalized linear real-token shift functional, not a success probability. Each model's recorded reference is about 0.85. Against MM, beta's generated-minus-recorded shift residual changes by -0.00531, episode-bootstrap 95% interval [-0.00789, -0.00247]; it provides no movement improvement here. The other switched arms also have slightly worse shift residuals. This does not establish a full-recipe failure from initialization.

Paired 2,000-bootstrap intervals are conditional on these states, renderer keys, model seed and training suffix; they do not include variation across training seeds. For beta, the change in sensor variance is -0.006383 [-0.007539, -0.005228], and dark G1 changes by -0.021287 [-0.037205, -0.010038]. Stronger MSE's dark G1 change includes zero.

## Physical counter checks and the continuing gaze failure

32 reused exploratory dev contexts: eight each for wood/drink x appearance/increment, four samples per context. Every arm's own reconstruction renders the real counter into an exact-template support ball correctly at both covering gazes (100%). Generated successes below require both the correct value and support. UNKNOWN remains in the denominator. Support balls have radius half the nearest other-template distance, with a 0.001 u8-L2 boundary tolerance; exact glyphs pass, closest-pair midpoints and all 700 random images fail. This prevents an ambiguous blend from being forced into a seemingly correct digit.

| Arm | Wood, rule gaze | Drink, rule gaze | Wood, other covering gaze | Drink, other covering gaze |
|---|---:|---:|---:|---:|
| MM | 96.9% | 71.9% | 34.4% | 15.6% |
| NM | 78.1% | 45.3% | 23.4% | 0.0% |
| MN | 92.2% | 70.3% | 35.9% | 10.9% |
| NN | 78.1% | 51.6% | 25.0% | 1.6% |
| BM | 95.3% | 71.9% | 25.0% | 9.4% |
| SM | 84.4% | 60.9% | 29.7% | 0.0% |

MM already improves counter generation over the shared checkpoint-5 start; gains versus that start cannot be credited to a new loss. Beta's rule-gaze wood/drink rates are roughly comparable to MM, not a demonstrated additional consequence benefit. The panel is small and reused.

For beta at the other covering gaze, even counting ALL unknowns as correct gives wood <=29.7% and drink <=17.2%, far below its rule-gaze verified lower bounds of 95.3% and 71.9%. Both real crops are readable, so the persistent large gate is not explained by the tested real digit reader failing. This is the same physical-counter prediction generalization issue, not solved by nuisance filtering.

Exact NOOP branches use the same real history, a consistently recomputed belief action AND denoiser action, and identical sample noise. Beta has zero verified false increases in 256 NOOP outputs, with three unknowns. MM also has zero verified increases (five unknowns); MN has one verified false drink increase. These are bounded diagnostic rates, not a global zero-error guarantee.

Independent-process MM repeats changed one nearest-count label and one support decision among 256 DO samples; NOOP count labels were unchanged, with one support decision changing. Native GPU evaluation is therefore not bit-identical across processes. Small counter differences are treated cautiously. See `repro/CHECKS.json`.

## Optimization is part of the intervention

| Arm | Median pre-clip gradient norm | Denoiser update norm at step 256 | Denoiser displacement from start |
|---|---:|---:|---:|
| MM | 2.98 | 0.047018 | 1.2155 |
| NM | 976.43 | 0.000854 | 0.2896 |
| MN | 261.48 | 0.001514 | 0.3588 |
| NN | 906.40 | 0.001205 | 0.2953 |
| BM | 11.57 | 0.013738 | 0.9924 |
| SM | 637.42 | 0.001477 | 0.3087 |

These are measured parameter changes, not gradient-norm shares presented as optimizer shares. Swapping loss form and units reconfigures coupled clipping and Adam's moment history. Thus generation changes after a short switch cannot be attributed only to selective uncertainty attenuation. The transient under inherited Adam moments need not reproduce a from-scratch recipe.

SM uses a fixed TSP multiplier 713.6395, calibrated on the first TRAIN batch with zero optimizer steps. Its observed first total norm is 1008.919 versus NM 1008.943 (within 0.003%); initial denoiser-update norms match to numerical precision. Later median norms differ (637 versus 976), so this is an initial-dose control, not an exact matched optimizer trajectory. It is a separating diagnostic, not a proposed reweighted training objective.

## Native route audit: qualify the broad reward-domination claim

Full temporal gradients of two native streams at each saved checkpoint, weighted by that checkpoint's actual harmoniser. Snapshot norms, not update attribution or whole-training averages.

| Snapshot | Periphery TSP | Periphery reward | Fovea reconstruction | Fovea reward |
|---|---:|---:|---:|---:|
| base05 | 53.4849 | 4.1501 | 25.3008 | 0.8384 |
| base10 | 30.4330 | 2.3930 | 5.8802 | 0.1462 |
| p1f05 | 1.7072 | 5.8010 | 0.1218 | 0.5816 |
| p1f10 | 0.4423 | 1.1237 | 0.0519 | 0.0488 |

The balance changed markedly. But “the fovea is trained mostly by reward” is not uniformly true in these snapshots: at P1-F checkpoint 10 reconstruction and reward norms are similar; at checkpoint 5 reward is larger. At checkpoint 10 the periphery's change-map gradient also exceeds reward. Pooled encoder shares cannot establish every module's training balance. TSP and reconstruction share a decoder, so their losses are not fully independent module-training switches.

## Frozen predictive diagnostics and limits

Original versus P1-F checkpoint-10 bright sigma-5 denoising loss is about 0.01075 versus 0.01945 (roughly +81%). Fresh renderer static is exactly zero there. That rules out explaining every observed change by fresh nighttime static alone. It does not establish why that bright loss changed, since the encoders define different coordinate spaces and may retain different useful detail. Independent earlier movement/count results, rather than latent loss alone, establish semantic regressions.

For independent generated samples and renderer draws, `target variance + generated variance + squared mean mismatch` equals all-pairs MSE exactly (checked to 1e-5). This is an accounting identity, not a proper generative-quality test: valid target variability itself increases pairwise MSE, and a fixed physical future is not the complete belief-conditional outcome distribution. It is especially not an irreducible floor for finite-noise denoising, which sees a noised target. No percentage of the historical causal regression is inferred from this decomposition.

An exploratory, deterministic illumination sweep (.55, .70, .85, 1.0, zero static at all four lights) gives peripheral variance 0.01378 original versus 0.01560 P1-F, only about 13% larger; fovea and lighting-latent variation decrease. The large fresh-static effect is not a uniform amplification of every appearance perturbation. The sweep is not a one-step drift estimate or a causal explanation of bright errors.

## Literature and decision implication

[Faithful regression](https://proceedings.mlr.press/v206/stirn23a/stirn23a.pdf) guarantees mean-only regression equivalence under its assumptions, not useful dynamics latents or nuisance invariance in this joint objective. [Beta-NLL](https://arxiv.org/html/2203.09168) explicitly discusses the trade-off between attenuating genuine noise and ignoring important hard examples. [HarmonyDream](https://proceedings.mlr.press/v235/ma24o.html) motivates balancing supervision, not immunity to loss-unit changes or rare-event protection. [Noise2Noise](https://proceedings.mlr.press/v80/lehtinen18a/lehtinen18a.pdf) and [Noise2Self](https://proceedings.mlr.press/v97/batson19a/batson19a.pdf) explain why noisy squared-error targets do not automatically imply noise chasing; our current-frame inputs contain the same target noise, so their independent-noise/blind-spot contracts do not apply directly. More detail: [RESEARCH.md](RESEARCH.md).

The user's hybrid is now supported as a local filtering compromise. Keeping faithful fovea grounding is reasonable given the existing digit recovery and these controls. Beta TSP does not enforce a useful periphery/fovea capacity gap, prove additional value of looking, fix the action/gaze association, or solve minority physical-event generation. Its scale can downweight an important dark object that is simply difficult to recognize. Newly trained entity readers, longer recursion, decision value and an independent training seed remain outside this bounded test.

Before a full loss recipe is called a fix, its claim must be narrow: nuisance retention and optimization balance, with counter/scene regressions checked separately. These results do not warrant saying that the whole problem is solved, that beta=.5 is optimal, or that a learned fixation chooser will automatically remove the gaze gate.

## Runtime and reproduction

Each training arm completed 256 updates in about six minutes; six arms total about 36 GPU training minutes, plus bounded read-only diagnostics. NN first encountered GPU contention and SM's original retained-graph calibration exceeded memory; both failed before any optimizer update. Their logs and the original calibration snapshot are retained. Calibration was recomputed with three independent forward/backward passes under restored RNG, with no optimization. All completed arms retain the declared budget.

Protocol additions (user beta suggestion, illumination extension, support/NOOP instrument checks and the dose control) are stated in PLAN.md. Individual identities preserve the exact plan hash at their launch. No hidden result-based extension, checkpoint selection, full P1 launch or canonical-code edit occurred.

Entrypoints: `panel.py`, `forks.py MM|NM|MN|NN`, `beta_fork.py`, `calibrate_strength.py` then `strength_fork.py`; `read_panel.py NAME CHECKPOINT --generation --movement`, with `--paired-only` for the paired counter repeat; `routes.py`, `reader_checks.py`, `analyze.py`, `plot.py`, `verify.py`. Use the repository venv and module paths from the repository root. `lighting.py` is the explicitly exploratory illumination control.
