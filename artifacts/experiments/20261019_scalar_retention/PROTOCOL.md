# Scalar predictive regret versus scale-normalized prediction on PI beliefs

Registered2026-10-19, before new simulator targets, reference fits or continuation.
User authorized proceeding, with bounded references and no inference from auxiliary
head improvement to world-model improvement. This is one finite retention study.
No actor, PI_ENTER, original checkpoint/source edits, automation or extra budget.

## Question and interpretation

Does scalar regret leave **more useful historical and action-conditioned
information accessible through the actual finite-capacity PI belief** than a
scale-normalized proper predictive objective, at comparable cost? Distinguish
accessibility through fresh fixed-capacity readers from universal information
retention, native generation or useful imagination. No upgrade to matrix training,
larger models, longer context, more steps or new objectives follows automatically.

## Data, labels and interventions

Reuse exactly the prior selected512 TRAIN root IDs from
`mechanistic_spatial_audit_v1/paired_ids.json`; retain live roots with at least15
stored observations. No event-based replacements. Group by native episode ID.
SHA256(episode ID) modulo10 assigns0–5 FIT,6–7 CAL,8–9 AUDIT. AUDIT is adaptation-
held-out TRAIN, not world-pretraining-held-out. Final evaluation uses the already
opened200 distinct native DEV episodes in `oracle_v1/panel.pt`. No sealed pool.

Recover exact native states through existing support-v2 replay. Recorded RGB is
always the real context. Check root renders exactly or under the independently
documented half-integer rounding equivalence (difference<=1, every differing raw
channel within1e-4 of a half integer). Check old KEY7 H1 labels on8 fixed TRAIN
sentinels. Any other replay discrepancy stops collection.

At every root take all17 first actions and **two** independent environment-key
sequences. Each root has one preassigned three-action blind continuation, uniform
over17 actions, shared across initial actions and keys, independent of outcomes.
Collect H1/H4 observations and native outcomes. Absorb terminal states; subsequent
reward is zero. This identifies those queried first-action effects under this
specified blind continuation, not arbitrary policy values or exact posterior laws.
Branches/keys are not independent episodes. Snapshot RNG forks do not integrate
the agent's hidden-state uncertainty; comparisons average over independent roots.

Native rewards, termination, counters and mob layouts are evaluation-only fields.
Reference/continuation scripts may read only observation-derived targets, actions,
context and split IDs. No semantic event weights or sampling.

## Fixed evidence and model interfaces

Frozen canonical Raw joint10k backbone, extra affine-free per-token LN and FP16
rounding; no learned CLS/patch projector. GPU FP32 encoder, IEEE/TF32off, eval mode.
Check native DEV context overlap against the existing cache (maxabs<=.002).

Fixed RFF bank:16 cosine features at each of three TRAIN-only median-distance
scales l/8,l/2,2l:48 functions/type/position. Five types: local H1, local H4,
spatial-pair H1, spatial-pair H4, temporal-pair(H1,H4). The generic partner of cell
p is (p+10)mod81 on the9x9 image grid, including all positions. Independent fixed
RFF matrices for192-dimensional local and384-dimensional paired inputs. Same
matrices at every position. Paired scale is measured from TRAIN contexts, not
outcomes. Each target is a nonlinear joint function where applicable; no profile
mean is a concrete imagined state. Total19,440 scalar functions. Two-key means
reduce target noise; full second moments remain available for proper-risk scales.

Use both original plain PI u3000 parents. Actual15-observation backbone, plus a
dummy future row matching native execution. Current action is supplied at root;
past outgoing actions align with their observations. Three tail actions are query
inputs, not observations. Train existing embed/action/space/time/layers/norm plus
one shared MLP future head (local belief256 + partner256 + action belief256 +
tail one-hots51 ->256,GELU ->240). No Raw-copy shortcut to this head. Emission,
scroll/edit/chance modules are unused/frozen; generation is not evaluated through
an unchanged emitter after changing its input representation.

## Bounded reference validation — one pass only

Fixed pool: copy profile; one full-history copy-residual MLP; its latest-only
control of identical nominal shape. Full inputs combine frozen original PI s1/s2
beliefs and action beliefs, local/partner Raw15-history and action tape. Latest
control repeats the latest observation with neutral past actions, recomputes the
frozen PI features and repeats Raw history. No new encoder/world is trained here.

Three episode folds within FIT produce OOF predictions; one all-FIT refit predicts
CAL. Exactly2families×(3folds+1refit)×300updates, batch32, AdamW1e-3/wd.01,
copy-residual output, variance-normalized mean loss; no sweep/early selection.
Reference phase hard cap20minutes GPU elapsed, including frozen belief extraction,
excluding shared data preparation. Stop/report if exceeded; do not extend.

History-blind baseline is a fixed action-tape linear ridge (intercept plus four
action one-hots, ridge .01 per sample), cross-fitted on FIT. Its TRAIN scale V has
floor max(1e-6,1e-4*median positive V). Candidate scalar skill s=R0-Rref is measured
on CAL, using independent episodes and all action queries. Qualification requires
positive skill on both predetermined CAL halves, a within-bank simultaneous
episode-bootstrap lower bound>0 (500 fixed resamples), and s>=.05V. Unsupported
functions remain measured on the full bank; no relevance/absence claim follows.

Gate: nonempty support in each of five types; full reference improves generic
within-root action-contrast risk over copy at H1/H4; full reference improves H4/
temporal predictive risk over latest-only. Both aggregate gains need positive
episode-bootstrap95% lower bounds on CAL. No DEV/semantic labels choose support.
If the fixed reference fails, stop this recipe; no extra reference family, budget
or synthetic test. Record an untested objective due to calibration failure.

## Matched continuation if the gate passes

Shared200-update head-only warmup per PI parent, frozen backbone, normalized mean
loss. Clone identical warmed head/body into SIMPLE and REGRET. Fresh canonical
AdamW groups preserving no-decay flags; lr1e-4,100-update linear warmup, wd.01,
clip1. Effective batch16 via four B4 microbatches; **1,000updates per arm**, both
parents; BF16/IEEE, TF32off. No dropout/noise view augmentation. Same sampled
FIT root/action/two-key-mean targets and optimizer budget within seed pair.

SIMPLE: mean over full bank of squared predictive errors/V.
REGRET: maximize scalar normalized excess risk over fixed qualified support, then
descend that selected function's risk. Choose function from previous running risk
estimates before drawing the update batch. Initialize/refresh on256 fixed FIT
root/action queries every100updates; identical monitor passes in SIMPLE. Between
refreshes update risk EMA with alpha.05 from detached batch excess risks; reference
OOF predictions stay frozen. Reference subtraction cancels target variance. This
is a finite-sample optimization recipe, not an exact population minimax guarantee.
Qualification differences are part of the treatment. Neither target geometry nor
bank/support changes after launch.

Save update0/500/1000 and complete optimizer/Torch/CUDA/sampler state every50steps.
No DEV checkpoint selection. Native parity, no future leakage, nonzero backbone
gradient, head no-Raw-input check, resume smoke, finite gradients, zero BN and
immutable-parent hashes precede production. Both objectives see identical batches;
reported costs include reference overhead, warmup and actual train/monitor time.

## Frozen common-readout evaluation: decisive endpoints

Fit the same **fresh**, independently initialized readout families on FIT for
every parent/arm, never reuse jointly trained future heads. Include a shared full-
dimension linear future-test reader, and global native-outcome linear ridge and
MLP128 (300fixed updates). No PCA bottleneck. Fit real-history and repeated-prefix
conditions separately to reduce distribution-transfer confounding. The repeated
prefix has latest frame repeated15times, neutral past actions and true current
query. This tests usable older-history information, not a universal memory proof.

Primary native quantities are cumulative native reward and continuation at H1/H4,
derived directly from simulator outcomes. Use actual individual branches for
proper risks; use two-key means for action profiles. Fresh readers on true next
Raw features are label/readout positive controls, not a posterior-law oracle.
Counters/mob maps are secondary interpretation only. No evaluation labels train
the backbone or select objectives/functions.

Primary action endpoint: H4 native-reward within-root action-centered MSE through
fresh nonlinear readers. Primary history endpoint: H4 native-reward risk benefit
of real15 versus repeated-prefix with separately fitted common readers. Compare
that benefit between REGRET and SIMPLE, and require real-history risk itself to
improve so worsening the repeated-prefix arm cannot manufacture success.

Positive retention support requires both PI seed-pair point effects in the
beneficial direction and episode-paired95% intervals above zero for the seed-mean
action and history gains, plus lower real-history H4 reward risk. Require no
resolved deterioration on full-bank fresh-reader future risk or continuation.
Linear-reader sensitivity is reported; nonlinear-only accessibility is labeled.
Use4,000 paired episode bootstrap draws, seed2026101928. Native consequence/event
support counts accompany scores. Fewer than20 independent relevant outcome/
action-opportunity episodes makes that endpoint underpowered, not a pass.

Report learned-head gains separately. If they fail to transfer to common readers,
there is no retention success. Mixed/negative/underpowered outcomes remain such;
no larger context, longer training, matrix escalation or actor pilot is automatic.
Comparability target: optimizer/monitor cost ratio<=1.25 and explicit amortized
reference overhead. If exceeded, report the cost qualification as failed rather
than giving one arm extra compute. Even a positive is evidence for accessible
information under this recipe, **not improved native imagination or decisions**.
