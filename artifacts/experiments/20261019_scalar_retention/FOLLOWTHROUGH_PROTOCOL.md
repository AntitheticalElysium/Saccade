# Prospective exploratory comparison after the user's big-picture correction

2026-10-19, before any continuation update or new common-reader fit. The original
`PROTOCOL.md` and failed gate remain unchanged. This is an explicit new analysis
decision, not a claim that the original gate passed. User's standing authorization
is the matched scalar-regret versus ordinary normalized-prediction experiment;
the latest correction asks why its candidate was discarded before testing it.

## Why proceed

NOTEBOOK R54b established action-conditioned consequence accessibility from PI's
belief (anchored first-step AUC .711/.697; whole-risk ranking gain over native
rollout .110/.077). Later independent PI localization established partial graded
consequence accessibility, with important qualifications. E17 separately showed
causal older-history use by earlier trained Mamba checkpoints. These do not prove
that every current PI belief contains every needed fact, but they make another
general demonstration that Mamba contains information unnecessary.

The fixed reference supplies7488 statistically qualified scalar functions and
some H1/H4 action skill. Its average H4 history advantage is unresolved. This is
a limitation of the current reference/bank, not an experimental result comparing
training objectives. The earlier decision to park scalar regret was too strong.
Proceed with a bounded direct recipe comparison; do not expand references to
make the old gate pass. Failure of the original gate is retained in interpretation.

## Fixed recipe and independent destinations

Reuse only the already collected and hashed `scalar_retention_v1/targets.pt`,
`reference/calibration.pt`, original PI s1/s2 parents, and the unchanged Raw/RFF
bank. No new collection, reference fit, qualification, support or denominator.
FIT only for all world/head training. CAL is closed calibration, AUDIT and opened
DEV are never used for checkpoint/objective choice. No sealed pool.

Training and new evaluation outputs go under
`artifacts/eda/scalar_retention_v1/followthrough/`. New sources have distinct
`followthrough_*.py` names. Original sources/checkpoints/caches are read only.
No PI_ENTER, actor, generator training, automation, service, queue or architecture
change. Raw remains frozen; actual existing PI input projection/Mamba/positions/
normalization plus shared future head are trained. This is not a joint-encoder
test or native world-emission repair.

For each PI parent,200 head-only warmup updates, then clone identical body/head
into SIMPLE and REGRET. Exactly1000 production updates/arm, effectiveB16 using
fourB4 microbatches. lr1e-4,100-update warmup, AdamWwd.01, preserve Mamba no-decay
flags, globalclip1, BF16/IEEE/TF32off. Identical root/action batches within seed.
No early/checkpoint selection or budget extension. Save0/500/1000, overwrite full
resumable optimizer/RNG/sampler/running-risk state every50. Code failure repairs
must preserve evidence and resume state, not restart an arm or change its recipe.

SIMPLE averages squared errors/V over all19440 original functions. REGRET selects
the worst normalized excess-risk function from the existing qualified7488 and
descends its risk/s. Select before drawing the current minibatch. Same256 fixed
FIT monitoring queries every100updates; EMAalpha.05 between refreshes. Fixed FIT
OOF reference errors; subtracting them cancels target variance. No minibatch max,
raw-input shortcut, PCA, learned target, native loss or changed emission support.

Before production, on disposable copies verify dummy-future causality, nonzero
input-projection/Mamba gradient, identical cloned warm body/head, no BN, preserved
no-decay groups and saved-state update reproduction. Report exact discrepancy;
require max FP32 parameter difference<=1e-7 and same-loss difference<=1e-6, with
identical optimizer groups/step counters/RNG. This prospective GPU tolerance
accounts for arithmetic reproduction; it is not a retroactive pass of the old
frozen-cache bitwise check. Three scratch updates (one to populate Adam moments,
then an uninterrupted versus restored next update) are discarded and counted.

## Evaluation fixed before updates

Do not evaluate changed beliefs through unchanged old PI emitters. Fresh identical
readers are fitted on FIT only, independently for parent/SIMPLE/REGRET and
real15/repeated-latest15 conditions. Full original dimensions, no PCA. Native
reader inputs: all81belief vectors256, action belief256, blind tail51. Linear
ridge .01 per FIT query and MLP128/GELU→4,300 AdamW1e-3/wd.01 updates, B128,
identical initialization and batches. FIT-only coordinate standardization with
std floor .1; FIT target std floor .001. Mean squared standardized label loss;
clip continuation predictions to[0,1] for Brier scoring. Labels: native cumulative
reward and continuation atH1/H4, two-key means for fitting, individual-key proper
risks for evaluation. Labels never train or select the backbone/future head.

Fresh shared linear future-function reader: full819 inputs→240 outputs with
intercept, FIT-only per-function mean and sqrt(V) target normalization, ridge .01
per token query. Score all19440 functions, including unsupported ones, with
individual-key second moments. No selection on the jointly trained future heads;
their full-bank errors are reported separately.

Include native readers on the true two-horizon Raw futures (one realized key,
matching native labels) as a label/readout positive control; it is not a law oracle
or an achievable forecast. Both native reader families and proper-risk/action-
contrast baselines are fixed. Scores on original parents contextualize what was
already accessible; parent differences alone are not effects of the loss.

Keep original primary endpoints: DEV H4 reward within-root action-centered MSE,
and real-history versus repeated-prefix H4 reward risk benefit. REGRET must improve
both seed-pair points and seed-mean paired95% episode intervals; real-history
reward risk must itself improve. No resolved deterioration in fresh full-bank
future risk or continuation. Linear-family sensitivity is reported.4000 fixed
paired episode bootstraps, seed2026101928; conditional on these two initialization
seeds and fixed readers. Report independent native event/opportunity counts.
<20 relevant independent outcome/opportunity episodes means underpowered, not pass.
AUDIT scores are secondary; no endpoint is replaced after seeing results.

The absent average reference history gain makes a negative history result less
diagnostic about every possible regret formulation. Nevertheless, mixed/negative
results stop this candidate recipe; no automatic matrix, longer budget or extra
reference. A positive fresh-reader effect is evidence of accessible retention
under this recipe, not coherent stochastic dynamics or decision improvement.

Report optimizer/monitor wall time, warmup, frozen reference overhead and shared
data cost separately; optimizer/monitor ratio target<=1.25. Do not infer comparable
end-to-end cost without including reference overhead. This is the one finite
comparison already requested, not a new architecture campaign.
