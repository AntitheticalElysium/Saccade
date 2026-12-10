# Fine writes and danger forecasts

The core runs used the saved four-store checkpoint in canonical
PlaceStream and original P1.5 for the initial danger study. No
optimization or canonical model edits were needed. All CUDA jobs ran
sequentially. The initial spatial smoke exposed the sampler's
fixed-read look callback requirement. The corrected smoke passed
before the full paired run. The first near-threat census used only
the first 128 frames and had no night support. The independent
expanded bank uses 256 frames. A result filename was corrected
after the native repeat without changing its contents.

## Archived terrain

48 held-out episodes and three common noise draws per case. The
source-to-return gap was 8–62 frames, median 19. The two stores had
the same position, target fixation, write weight, real history
and subsequent write values. Only the one source frame's fine
payload was varied. The temporal cache, Mamba belief and coarse
record in the query were the same across write conditions.

- All 48 causal interventions changed the store upon eligibility
  at t+5. The read was bit-identical through t+4. This route cannot
  deliver an acquired crop to the immediately following frame
  with the present four-frame write delay.
- The median difference at the queried slot was only 5.1–5.9% of
  the source value difference, across the four stores. The target
  route explicitly used the source pose in 25 cases. A read can
  still include its information through the fitted store.
- Current spatial memory lowered mean coarse-map MSE **54.0%**
  [46.3, 62.3] against an empty read on the exact same query.
  Archived target-cell error fell **99.2%** [97.1, 99.9]. This is
  a positive control on a terrain-return-enriched panel.
- Full-resolution source versus same-window blur changed the
  draw. The archived coarse-cell error reduction was **1.11%**
  [−1.62, +1.28]. The fine-latent difference was **−0.07%**
  [−0.52, +0.07]. RGB reduction was **0.47%** [−1.59, +1.91].
  The apparently larger coarse gain over deleting the entire fine
  value addend (+22%) has an interval crossing zero. It is less
  stable and deletion also removes the part available at coarse
  acuity.
- Supplying the exact stored source value at the target cell did
  not uncover a reliable fine-over-blur benefit for this terrain
  cohort. Direct fine yielded **−0.39%** [−0.86, −0.26] on the fine
  latent and **−0.73%** [−1.84, +0.51] on decoded RGB. Averaging
  during retrieval is one bottleneck, not a sufficient explanation
  for the null on these mostly coarse-readable targets. See the
  routing split below for the stronger explanation of small reads.

## Task evidence and recurrent history

The first P1.5 panel used 1,440 uniform looks across 48 held-out
episodes. Replacing the actual belief with another episode's
belief matched on action and lighting made native next-reward
NLL rise **0.0736 → 1.1287**. This intervenes on available
information rather than testing a newly trained replacement.

The history control in the **four-store checkpoint** gives the
current crop, action, outcome and full coarse record to all arms.
Only the older initial state of the Mamba scan changes. Native
next-reward NLL on those 1,440 uniform sites is **0.0713** with full
history, **0.4102** with the eight previous observations and the
current one, and **0.8498** with the current one alone. The full
history lowers NLL by 82.6% [77.2, 87.3] versus eight previous
frames. The fixed decoder's dependence on history survives the
memory fine-tune. Recorded-state resets are measurement
interventions, not comparisons between retrained architectures.

In the four-store archived generation test, substituting the
same episode's 16-step-stale belief with the correct store and
cache unchanged increases average map error. Relative to the
stale belief, correct belief lowers mean map MSE **17.5%**
[1.7, 35.0]. The median paired difference is small and the mean
is driven by some consequential cases. Removing each individual
episode leaves the mean direction unchanged. This is evidence of
incremental use of belief in the existing memory-equipped world.

## Danger-specific crop effect

In the initial native P1.5 panel, 21 night cases passed both TRAIN
readers' ambiguity check. Only eight were near the player. Two
had a health drop within three steps and none had one immediately.
In 88 already-readable cases with a matched empty crop from the
same frame, the fine/blur post-action belief shift was **0.509**
for the hostile window and **0.213** for the empty window. The
five ambiguous cases with that control do not establish the same
effect for truly peripheral-missed threats.

The independent enriched bank contains 416 natural night encounters
with a nearby hostile. Damage was intentionally enriched. The paired
native inputs share the real coarse view, actions, outcomes and
history; only fine versus blur differs. The native CUDA confirmation
reproduces the CPU result:

| Stratum | Paired cases | Negative-reward probability increase | Native reward NLL improvement |
|---|---:|---:|---:|
| All nearby night encounters | 416 | +1.50 pp [+1.01, +2.00] | +0.0433 nats [+0.0263, +0.0617] |
| Hostile readable in both blurred readers | 344 | +1.70 pp [+1.13, +2.30] | +0.0487 nats [+0.0292, +0.0697] |
| Readable, with immediate health drop | 186 | +3.08 pp [+2.05, +4.15] | +0.0885 nats [+0.0530, +0.1264] |
| Strong ambiguity check | 8 | −0.01 pp [−0.13, +0.12] | +0.0411 nats [−0.0071, +0.1143] |

"Readable" and "ambiguous" are probe-defined, not information-theoretic
certificates. The ambiguous group includes just two immediate health
drops. Its post-action belief moves (L2 0.591), and its directional
risk effect is unresolved. On the much better supported readable
group, better native prediction demonstrates that the crop branch
does carry some useful danger evidence into Mamba. A separate
three-step health-loss reader on that same subset improves by
0.0534 nats [0.0356, 0.0717] with the fine branch.

## Earliest eligible write on persistent night creatures

36 held-out cases where the same hostile kind remains at the same
world cell at t+5, two common noise draws. All 36 source writes
affect stored state at t+5. The target coarse error reduction from
the fine vs blurred write is **0.04%** [−0.46, +0.67]. Decoded RGB
gain is **−0.17%** [−0.72, +0.18]. Supplying the true source values
directly increases the raw fine/blur response. Its RGB error gain
is +10.77% [−3.35, +32.06], too uncertain to establish a benefit.
Reinstating the current memory read from its empty prior lowers
mean map error 3.43% [1.78, 5.29] on this dynamic panel.

**Where the read is attenuated.** Split both panels by the actual
query route. The source pose was read in 25 of 48 archived cases
and 15 of 36 hostile cases. On that subset, the median queried
read difference is about half the source value difference across
the stores. With a different donor, the median at the queried
slot is zero in either panel. Thus the tiny aggregate query
change is strongly related to which donor supplies that slot.
Even on the source-routed subset, RGB gain remains uncertain
(archive −0.40% [−3.80, +3.53], hostile +0.20% [−0.35, +0.51]).
Both spatial prediction panels use one-step generation from a real
history with recorded positions. See run/retrieval.json for the split.

## Reproduction

From the project root, run
`bash artifacts/experiments/20261203_fine_memory_danger/run_spatial.sh`
with a free GPU. The same module's `--night-mobs --draws 2 --batch 6
--name night_spatial` runs the follow-up. Run `danger` on CPU,
`near` with `LOC_DEVICE=cpu` and again with `LOC_DEVICE=cuda`, and
`history` with `LOC_DEVICE=cuda` from the same package. Use
`MAMBA_DETERMINISTIC=1 JAX_PLATFORMS=cpu` and bounded host threads.
The danger probes read the archived captures in 20261203_mamba_credit.
