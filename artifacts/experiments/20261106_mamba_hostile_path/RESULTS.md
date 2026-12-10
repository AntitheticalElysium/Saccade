# Fine-only hostile evidence crosses Mamba weakly; native danger stays flat

2026-11-06. Completed the authorized 250-background paired experiment, with the
F3 checkpoint 10 and all world weights frozen. No architecture or training change.
The inference pass took 513.8 s; the 36 fixed-budget diagnostic reader fits took 33.5 s.
Primary protocol: [PLAN.md](PLAN.md). Source/checkpoint binding: [PINS.json](PINS.json).
Mechanical issues and preserved failed smoke: [MECHANICAL_CHECKS.md](MECHANICAL_CHECKS.md).

```text
Real rendered fine crop: zombie identifiable
                    |
          fusion + frame projection + Mamba + memory projection
                    |
After-action memory: weak but above-chance hostile information
                    |
Frozen generator + outcome heads, all visual-cache K/V held fixed
                    |
Fine-only danger response: practically absent

Matched coarse-only route: substantially stronger memory readout
                          and a measurable native danger response
```

This demonstrates some fine-content transmission through Mamba, without
demonstrating useful native danger prediction from it. It does not locate a
uniquely broken layer, nor establish irreversible information destruction.

## Bank and controls

250 different dev episodes, actual source health 1 in 60 scenes and 2 in 190,
awake and light>=.8. Full real history length 30–1822 steps (median 103.5).
For each background, construct empty / one adjacent zombie / one adjacent cow
through the simulator's renderer. All 250 original states replayed bitwise to
the stored observations before editing. A separate pixel audit verifies that
both object insertions change ONLY pixels in the selected tile, in every scene.
Directions are balanced 64/61/66/59; no selection uses model outputs.

The source crop [3,4] covers the player and all adjacent cells. Fine-only replaces
only its fine tokens, keeping coarse tokens, lighting, history, incoming outcome,
action and fixation exactly fixed. Cow is a harmless-object specificity control.
Coarse-only supplies the zombie through coarse tokens with the empty fine crop.

Each input is processed through the same real-prefix carry and then NOOP.
Historical fixations use S1's fixed uniform sequence, not the learned chooser.
Readers receive the actual after-action memory tokens, not the current percept
embedding. The action-token residual is the same in every arm: new fine
information reaches this readout only through Mamba's convolution/recurrent
computation. This tests transmission across that action, NOT long-term retention.

Simulator verification uses 8 fresh common keys: zombie causes death 98.4%, empty
and cow 0%; four zombie scenes survive at health 1 after intrinsic recovery. Keep
all 250. **The injected cooldown is forced ready but is not observed by the world
model. 98.4% is therefore NOT its correct belief-conditioned forecast target.**

## 1. Is fine hostile content accessible after Mamba?

Fit on 200 backgrounds, test on 50 disjoint backgrounds, all three object variants
kept together. No test-selected epochs or hyperparameters. Three reader fits per
route: logistic regression and two 64-hidden MLP seeds. World weights stay frozen.
Classification task: empty / zombie / cow (chance 33.3%).

| Evidence / readout | Held-background3-class accuracy, range of the3 fits | Zombie-vs-other AUROC |
|---|---:|---:|
| Raw fine tokens, zombie/cow in fine crop |98.0–98.7%|1.000|
| After-action memory, fine-only evidence |36.7–42.0%|.565–.585|
| After-action memory, coarse-only evidence |76.0–79.3%|.872–.903|
| After-action memory, both sources |76.7–81.3%|.909–.930|

Fine-only MLPs:41.3%[37.3,46.0] and42.0%[38.0,46.7] accuracy; zombie AUROC.585
[.561,.626] and.582[.559,.622]. Intervals bootstrap held-out backgrounds and are
conditional on each fitted reader/checkpoint; they do not include world-seed
uncertainty. Both MLPs fit their training labels 100%, so their weak held-out
reading is not failure to optimize the small diagnostic task.

Random-label control tasks on the same fine-only memory give 32.0–33.3% accuracy
and AUROC.505–.519. In the coarse-only arm, the raw fine tokens are bitwise
identical for all three identities; their readers give exactly 33.3%/.500. These
are useful negative controls against leakage and memorization claims.

Fine-only zombie-versus-cow discrimination using unrenormalized zombie scores is
.575 linear and.602/.600 MLP; this modest signal distinguishes hostile identity
from generic object insertion. The conditional two-class score has near ties
whose float32/float64 ordering differs; retain its original-precision results,
but do not base the interpretation on that fragile statistic.

**Supported:** some content associated with the hostile does cross Mamba, but
it is much less accessible than either the raw fine evidence or matched coarse
evidence. These finite reader tests do NOT measure the fraction of all
information retained and cannot separate fusion, global projection, Mamba and
memory projection as unique causes. Numerical memory RMS changes are .00842
fine-only versus .20684 coarse-only; this is connectivity/scale evidence only.

## 2. Does the frozen world use that information for future harm?

16 independent future draws per background/condition,16-step cascade sampler,
common sampling randomness. Total 24,000 generated futures. The five isolated
conditions use the SAME full denoiser cache, including fine K/V. Only the
Mamba-derived after-action belief/memory changes. Therefore native differences
cannot bypass Mamba through the previous fine cache. Future fixation is [7,1].
Reward is marginalized analytically; continuation is then marginalized over all
256 reward bins, without adding reward-sampling noise.

| Current evidence supplied to Mamba; cache always empty-current | Predicted death | Predicted negative reward |
|---|---:|---:|
| Empty coarse + empty fine |0.27495%|0.5540%|
| Empty coarse + zombie fine |0.27496%|0.5854%|
| Zombie coarse + empty fine |3.9539%|5.4883%|
| Zombie coarse + zombie fine |4.1797%|5.7360%|
| Empty coarse + cow fine |0.27492%|0.5552%|

Paired scene-level contrasts:

- Fine-only minus empty: death +0.0000082 percentage points,95% interval
  [-0.0000038,+0.0000286]; negative reward +0.0314pp[-0.00022,+0.09444].
- Coarse-only minus empty: death +3.679pp[2.847,4.535]; negative reward +4.934pp
  [3.974,5.962]. The Mamba route can affect these native predictions.
- Both sources minus empty: death +3.905pp[3.040,4.821].

The fine-only death effect is tiny in every background: maximum +0.00236 pp.
Negative reward has 2 backgrounds with positive effects >1 pp, maximum +6.25 pp,
with 16 draws per scene. These rare effects are preserved in SCENE_EFFECTS.json;
they do not establish a reliable fine-only harm response. Do not say that
literally every fine perturbation had zero behavioral effect.

In the declared *natural both-visible* capability reference, the current zombie
also enters the visual cache. Generated local zombie presence becomes 77.2%
(versus 0.625% with both-memory evidence but an empty-current cache). Predicted
death is 8.766%, negative reward 12.948%. This shows that consistent visual context
supports creature generation and a danger response on these SAME backgrounds.
It is not the isolated Mamba contrast, and the forced hidden cooldown prevents
using its gap to 98.4% as a calibrated measure of prediction error.

Actual simulator successors passed through the same heads give 98.397% death
on zombie futures, matching 98.4% actual death, and essentially 0% on safe futures.
The head can recognize the visible death outcome; a failure to read an already
generated death is not the explanation for the fine-only null here.

The local frozen creature reader is correct on 100% of real selected-cell
zombie/empty/cow successors. A supplementary whole-map `zombie_any` readout had
a mask bug: it included the player's cell31, which S1 excludes during reader
training. That produced 46.4% false positives on real safe scenes. Preserved the
original output and corrected only this supplementary scope in `reader_scope.py`,
using the SAME saved futures, with no generation or refitting. All local creature
decisions are verified unchanged. On the valid62 cells, real safe false positives
are0%, zombie recall100%; generated presence is8.00% empty,8.025% fine-only,
8.775% coarse-only,8.725% both-memory,97.325% natural-both. See
`READER_SCOPE_AUDIT.json`. The original whole-map metric is invalid; primary
local-creature and harm comparisons are unchanged. Generated-latent reader error
remains unknown.

## 3. What this resolves, and what it cannot

- **Resolves bounded transmission:** fine evidence is not completely cut off;
  weak semantic information is readable after the action through Mamba.
- **Resolves bounded native use:** no meaningful fine-only death response is
  demonstrated, while matched coarse evidence through Mamba does change danger.
- **Leaves the location open:** this experiment does not identify global
  projection versus Mamba versus decoder use as the unique bottleneck. A weak
  probe is not proof of irreversible erasure; a positive probe is not native use.
- **Leaves training motivation open:** at 3x3, fine/coarse disagreement about a
  bright adjacent zombie is artificial. A model trained with redundant fine
  evidence may rationally trust coarse input. This is a route stress test,
  not proof of natural foveal usefulness or a justified architecture repair.
- **Leaves duration open:** one observation plus one action does not establish
  retention through many steps or subsequent distractions.

The real prefixes are not all safe histories: 217 original current frames had a
visible hostile before editing, and only 22 histories lacked visible hostiles in
the previous 8 frames. This source-only audit was added after launch, before
reading model outputs; no cases were excluded. In the 22-case descriptive subset,
fine-only death still stays flat, whereas both-memory increases it 7.386 pp.
This limits the explanation that the aggregate null is solely already-known
danger, but the subset is small and not the primary predeclared cohort.

One world seed was tested; reader seeds are not world-seed replicates.
The inference weights stayed fixed; only diagnostic readers were fitted. No
architecture fix, extra candidate search, or new training run was launched.

The accessibility/native-use distinction follows [Elazar et al. 2021](https://aclanthology.org/2021.tacl-1.10/);
the control readers follow the caution in [Hewitt & Liang 2019](https://aclanthology.org/D19-1275/).

## Reproduce / review

From repo root with the project venv. Runtime reader dependencies are pinned in
`reader_dependencies.log`; they were installed outside the shared environment.

```sh
JAX_PLATFORMS=cpu .venv/bin/python -m artifacts.experiments.20261106_mamba_hostile_path.build
JAX_PLATFORMS=cpu .venv/bin/python -m artifacts.experiments.20261106_mamba_hostile_path.run --seal
JAX_PLATFORMS=cpu .venv/bin/python -m artifacts.experiments.20261106_mamba_hostile_path.run --smoke
JAX_PLATFORMS=cpu .venv/bin/python -m artifacts.experiments.20261106_mamba_hostile_path.run
PYTHONPATH=/tmp/saccade-mamba-reader-deps .venv/bin/python -m artifacts.experiments.20261106_mamba_hostile_path.analyse
JAX_PLATFORMS=cpu .venv/bin/python -m artifacts.experiments.20261106_mamba_hostile_path.audit --gpu
PYTHONPATH=/tmp/saccade-mamba-reader-deps .venv/bin/python -m artifacts.experiments.20261106_mamba_hostile_path.audit
JAX_PLATFORMS=cpu .venv/bin/python -m artifacts.experiments.20261106_mamba_hostile_path.reader_scope
```

Read raw `native_results.json`, `native_summary.json`, `probe_results.json`,
`probe_predictions.json`, `PROBE_AUC_INTERVALS.json`, `SOURCE_CONTEXT.json`,
`CONTEXT_SUBGROUPS.json`, `GPU_AUDIT.json`, `READER_SCOPE_AUDIT.json` and the two completion status files.
`bank.pt`, `features.pt`, `probe_models.pt` and all 250 raw future-latent files
remain locally available, ignored by git. `source_snapshot.tar.gz` preserves the
original pinned text implementation independently of later shared-tree edits.
