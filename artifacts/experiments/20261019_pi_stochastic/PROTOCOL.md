# Frozen-PI conditional generation control

Registered 2026-10-19 before extraction, fitting or evaluation for this study. User authorizes empirical resolution of
memory and stochastic-generation questions. Run only after the separately scheduled memory jobs, never concurrently with
another research GPU job. Plain PI seeds1/2, frozen original u3000 representation/belief/afterstate; no PI_ENTER or actor.

## Unresolved question

The fixed PI chance channel can only permute map tokens, so fixed-afterstate type counts and HUD cannot vary. Accessible
future-location marginals do not prove coherent chance or reveal a good arrival distribution. R29's categorical local
content generator restores arrivals while injecting noise; repeating it cannot establish a general solution.

Test whether a **joint continuous conditional distribution of residuals around frozen PI** expands useful stochastic
support while retaining persistence. Hold representation, recurrent belief, data and afterstate fixed. Include the same
new head trained as a conditional mean, to separate added readout capacity from sampled distributional prediction. This
is a bounded head-only test, not a replication of JEDI or evidence that diffusion generally solves world models.

## Data and controls

Reuse the40960 existing TRAIN tape draws, observed histories8..15, current/successor Raw tokens, episodeFIT/CAL/AUDIT folds
and inverse row-exposure weights. CAL unused. Original worlds previously saw TRAIN/AUDIT. DEV is the opened200-episode
panel and existing32-key simulator forks, no sealed set. Recompute all frozen features in matchedFP32, cacheFP16, never
update world/encoder parameters or BN. Full cache/source/checkpoint hashes checked; TRAIN/DEV episode overlap zero.

For each seed, cache local belief256, global outgoing-action belief256 and deterministic PI afterstate
`a=LN(world.reference(...))`. Target is `r=(real_successor-a)/scale`, where weightedFIT-only residual RMS sets `scale` so
`RMS(r)=.5`. Input conditions per cell: current Raw192, a192, local belief256, global action belief256, outgoing action17.
No future feature/semantic label enters conditioning. World snapshots and original artifacts read only.

Two arms per seed, same initialization/data order/batch/update/optimizer: conditional-mean residual and EDM denoising.
One spatial transformer head: width256,3 pre-LN attention+FF layers,4 heads,FF512, learned81-cell positions, no dropout/BN;
input includes a192-D perturbed residual and a64-D sinusoidal noise embedding, output192. In the mean arm these two inputs
are fixedzero; all remaining parameters and forward capacity are identical, but diffusion sampling uses more evaluations.
It is example/update matched, not inference-FLOP matched. Final states are `LN(a+scale*r_hat)`. No edit/terrain/mob mask,
codebook, identity labels, event weighting or hand-coded appearance rule. All81 patches are eligible for residual change.

EDM equations follow Karras et al., preconditioning/loss defaults sigma_data=.5, log-sigma normal(mean−1.2,std1.2).
Weighted squared denoising error with weight `(sigma²+.25)/(sigma*.5)²`; mean arm weighted residual MSE. AdamW1e-4,
warmup1000,wd.01,clip1, batch32,10000updates. Fixed snapshots1000/4000/10000 and AUDIT curves. Final checkpoint primary;
noDEV tuning or automatic extension. FP32 training/evaluation initially, no need for precision optimizations on this head.
Exact optimizer/RNG resume checks. Sampling: Heun18steps,sigma80→.002,rho7,churn0, final0, FP64 integration with FP32 net,
M8 samples. Paired standard-normal draws across seeds/controls where meaningful. Point arm is deterministic.

## Checks and interpretation

Before launch: frozen-world digest/eval/noBN-update and causal dummy-future checks; train/current/successor coordinates
verified against the existing tape; loss/preconditioning algebra checked against independent scalar formulas; oracle
conditional-Gaussian denoiser plus solver approximately reproduces known moments; point arm residualzero reproduces a
within float tolerance; gradients reach only new head; two-update exact-resume check. Preserve failed checks/logs.

First evaluate teacher H1 at every real context in the same200episode panel, with native frozen PI, conditional mean,
EDM, exact-current-copy and real-successor-reader ceiling. Both bank/real readers, bright and readerTEST50 sensitivities.
Proper joint mob occupancy ES, type-count energy score, any-presence Brier (finite-M corrected), calibrated arrival rate
when type currently absent, terrain persistence/camera correctness, health/resource delta MSE/discrimination. At the root,
score samples against all32 exact simulator successors. More nonzero count variance is insufficient: distribution scores
and persistence must improve. Fixed4000 episode bootstrap. No claim of decision value from occupancy or readout alone.

If held-out H1 is not a useful distribution under these joint/proper scores, record failure and do not spend on a full
recursive generator evaluation. If it improves resolved zombie+joint mob ES over **both native and mean**, with terrain
accuracy loss bounded to≤1percentage point at both seeds, proceed to existing H4/H8/H16 recursive/fan evaluation with the
same frozen belief/noise/readers. This is a resource gate for evaluation, not selection of a checkpoint or success proof.
If the two seeds disagree, report mixed. A failure is bounded to thishead/recipe/data and cannot prove useful information
is absent; a success cannot establish memory, persistent sampled unknowns or actor usefulness. No architecture promoted.

Sources: https://arxiv.org/abs/2206.00364 ; author implementation `NVlabs/edm` training/loss.py, training/networks.py,
generate.py (reviewed2026-10-19). JEDI https://arxiv.org/html/2605.13013v1 motivates latent conditional generation but changes
encoder/reward/training exposure too; this test deliberately holds those fixed. Local executable equations/source hashes
are recorded, rather than treating paper-level similarity as implementation identity.
