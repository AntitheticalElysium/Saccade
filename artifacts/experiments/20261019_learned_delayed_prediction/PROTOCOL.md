# Learned delayed prediction: fixed CPU protocol

Registered 2026-10-19, before data generation or neural fitting. This is a new,
explicitly requested synthetic study, not a restart of the held PI generator.
No Craftax data, model, source, checkpoint, sealed panel or actor is used.

## Question and scope

Can an ordinary learned recurrent predictor, trained on observations alone,
learn to treat persistent hidden changes differently from iid observation
corruption? Does adding delayed queries help relative to next-step learning?
The theorem concerns population predictive sufficiency and identifiability under
specified assumptions, not convergence of SGD or recovery of physical labels
on every ambiguous observation. See PROOF.md.

## Environment and independent data

Each independent episode chooses regime R uniformly in {0,1}, then a fair hidden
bit S0. Hidden flips have rates alpha=(.08,.02); independent observation flips
have rates beta=(.02,.08). Observed X=S xor noise. R is constant within an episode.
Generate 72 observations. Inputs are observations 0..63; query lag k in {1,2,4,8}
targets observation 63+k. No actions or rewards. This deliberately extends the
previous known-model oracle diagnostic into a learned-model test.

TRAIN=131072, DEV=8192, TEST=32768 episodes; generator seeds
2026101921/2026101922/2026101923. Separate files and split-specific random streams.
Only TRAIN observations are loaded by optimization. Hidden states, regimes,
rates and oracle posteriors never enter its loss. The parameters describe the
generator, not an HMM architecture supplied to the learner. TEST is generated
before fitting but not scored until all fixed final checkpoints exist.

## Fixed matched arms and budget

Three initialization/data-order seeds: 11,29,47. Each uses a 1-layer GRU width32
and shared MLP decoder [32+4,32,1] with tanh, lag one-hot input. Binary observations
are mapped to +/-1. No BN, LN, dropout, encoder or separate latent teacher.

* multi64: 64 input observations; one uniformly sampled lag per row/update.
* next64: same 64 observations, always query lag1.
* multi1: same architecture and multi64 query schedule, but one input observation.

All arms: 4000 Adam updates, lr .003, batch128, gradient clipping1, no weight decay.
Identical initialization, observed training episodes and order within seed;
one BCE target per row in every arm. Different contexts change computation but
not trainable capacity or target budget. No claim of matched FLOPs. next64's
untrained lag2/4/8 decoder inputs will NOT be evaluated as trained forecasts.
Checkpoints at updates500/1500/4000 are evidence curves; final4000 is primary.
DEV observed-target scoring is descriptive only, never checkpoint selection.
No extensions or hyperparameter search after inspecting DEV/TEST.

CPU mechanics benchmark, before this registration: random tensors only, GRU32,
128x64,40 updates: .0151s/update with1 thread, .0123s with2. Each seed runs its
three arms serially, at most three seeds/two threads each concurrently, nice10.
GPU is occupied by the registered PI evaluation and remains unused here.

## Primary tests and required interpretation

1. Held-out Brier and BCE versus fair coin, current-observation-only learned arm,
   current-observation copy and exact finite-history Bayesian forecasts. Compute
   per-episode paired intervals (2000 bootstraps), plus report all three seeds.
   Common comparison next64 versus multi64 uses lag1 only.
2. A natural shock panel: last observed bit changed after at least three equal
   observations. Separate actual clean hidden flips from observation corruptions
   using held-out generator labels, exclusively for scoring. Measure direct
   forecast confidence in the new symbol and discrimination between those causes.
   Same observed history can have either cause: perfect event classification is
   impossible; calibrated probability and oracle-relative regret are the target.
3. Fixed diagnostic linear readers (ridge logistic, L2=1e-3, 500 full-batch Adam
   steps, lr .03) fit to frozen states from 8192 independent TRAIN episodes, scored
   on TEST, for hidden bit and regime. Diagnostic labels do not modify the world.
   Equal capacity/procedure; include raw-current-bit reader. These are accessibility
   checks, not primary evidence of unsupervised learning or unique latent recovery.
4. Forecasts across lag1/2/4/8 test persistence timescale. Lag8 alone can wash out
   a real state; next-step learning is a serious alternative, not a strawman.

Mechanics: compare the oracle with hidden-path enumeration; derive the correlation
identity independently with transition matrices; check time indices, shared data
orders/initial states, label exclusion, finite gradients, source and data hashes.
Episode IDs are (split,episode), independent by construction; same-observation
sequence collisions, if any, are not episode identity leakage (binary sequences
can coincide by chance).

## Secondary falsification and limits

Use each trained lag1 conditional as a normalized autoregressive model for the
next8 observed bits, carrying the GRU state. Compare joint log score with the
exact model on TEST. This evaluates one learned sequence law; separate marginal
heads do not by themselves establish coherent joint imagination. Carrying past
64 inputs is a small explicit length extrapolation; report it as such.

A positive result establishes observational persistence/noise learning under iid
noise and stationary dynamics. It does not establish visual invariance, general
physical identifiability, causal action consequences, spatial addressing, novel
object generation, optimal compression, PI improvement or actor readiness.
If multi64 matches/loses to next64, delayed queries have not earned preference.
If neither learns, the mathematical population statement survives but this neural
demonstration has failed at its fixed budget. Preserve that result.
