# Relocalization, the reset flag and the rover

The earlier statement that the spatial index used no privileged geography was wrong. [The historical collector](../20261218_phase2/collect.py) compares the actual reset location with the initial location and supplies the resulting boolean to the spatial index. Absolute coordinates do not go into the neural network. Changing the evidence available to attention is enough to carry privileged information. The historical experiment files now disclose this. No recorded score has been changed.

| Source | Later lives | Started elsewhere | Distinct affected world trajectories |
|---|---:|---:|---:|
| Balanced TRAIN, complete | 5,549 | 360 | 15 |
| Original crossed-law evaluation | 918 | 16 | 2 |
| Two subsequent crossed-law panels | 1,898 | 42 | 6 |
| Phase 2 visual evaluation | 2,097 | 38 | 4 |

Claude's 376/6,467 (5.81%) is the first two rows. In the exact 768-observation Phase 5 training prefixes, 36 shifted starts affected 4,617/165,888 observations (2.78%). None of the 1,532 sampled visual cases had such a start or an excluded earlier shifted life. That selection required registration. The separate long-window guard and the training distribution are outside this narrow finding. Forecasts do not directly read spatial eligibility, though the world weights were learned together. [Audit](origin_counts.json).

Every one of those 376 respawns has an occupied home tile. The observed blocks were 185 young plants, 56 ripe plants, 102 crafting tables, 24 furnaces and 9 stone blocks. The [current respawn function](../20261217_persistent_world_laws/laws.py) picks the nearest legal point. Placing the avatar on the original tile without doing anything about the obstacle would be an invalid reset. [Occupancy audit](occupancy.json).

## Can sensors recover the offset?

This diagnostic uses the 62 learned camera correspondences with at least one third overlap. The learned matcher is trained on pairs of observations inside uninterrupted lives, supervised by the sum of the measured movement increments. No reset label, geographic ground truth, terrain or law trains the matcher. It scores candidate translations by appearance agreement and uses the periphery and light. We tested a closed set of candidate translations and an open-set variant with unrelated maps as additional negative pairs. No entry in these arrays was supplied to Saccade. This is a diagnostic model, separate from the proposed canonical agent.

Across the 2,816 later lives of the three crossed-law panels there were only 58 shifted starts. These trajectories share maps across law variants. The errors are clustered and estimates are exploratory. With a known home, using a 0.90 match threshold and falling back to the original home on uncertainty gives:

| Observations since reset | Shifted starts corrected | Spurious shifts | Total errors | Confident matches on 2,816 unrelated-map trials |
|---|---:|---:|---:|---:|
| Assume same throughout | 0 | 0 | 58 | — |
| 1 | 50 | 17 | 25 | 396 |
| 4 | 53 | 12 | 17 | 381 |
| 8 | 50 | 11 | 19 | 296 |
| 16 | 40 | 15 | 33 | 219 |

Using the first four views excludes useful time at the very beginning. The extra observation cannot affect a preceding prediction. These figures are offset errors after seeing the evidence. If an observation has not yet arrived, its information cannot be used. More frames can move the camera outside the overlap region. Evidence accumulation was a follow-up on inspected worlds.

Training with the no-match class eliminated the 381 false cross-map matches at the same threshold in the four-view test. It accepted only 336 of 2,816 starts and corrected 7 of the 58 shifts. On 17,280 held-out within-life pairs with real movements, the open-set matcher accepted 10,118 pairs and missed one accepted translation. On their unrelated-map negatives it falsely accepted 21. Do not use the denominator of accepted pairs as if this were full-coverage success. Earlier negative controls that inadvertently paired some maps with a different variant of themselves were removed, the negative pairs now exclude the same lane across every variant. [Raw translation test](relocalize.json) · [Rejection](abstain.json) · [Multiple observations](sequence.json).

## Recommendation

Use an explicit, physically valid home contract in AP1. Preserve a passable reset site by environment construction if that rule is acceptable. Otherwise signal the measured return relative to a home reference when that instrument exists, or start a local submap with uncertain alignment. A fixed reset contract is an environmental assumption and changes what can be placed on that tile. Neither the simulator's secret equality flag nor an assumed origin at a physically different spawn is a valid general solution.

Keep a separate localization challenge. At loss of pose, continue remembering relative relationships locally. Recover a distribution over transforms from independent repeated observations, require corroboration, and permit reversible merging. For continuous drift, test injection of small incremental translational and angular error in a separate odometry experiment. A discontinuous reset on an exact top-down lattice cannot answer whether that works. [Relevant biological and robotics evidence](RESEARCH.md).

## Does correcting location help the actual prediction?

I went back to the same three panels and scored a real prediction eight observations after each eligible reset. No special coordinates were supplied to the periphery encoder, Mamba or denoiser. Only the retrieval index changed. The four-view estimate is available before that forecast. I enrolled every trajectory with a true displacement or any predicted correction and twelve neutral control trajectories. Other trajectories have identical assignments in the home, exact and learned conditions. The intervention tests memory registration at fixed recorded inputs, not the behavior of a newly trained agent.

| Spatial assignment on the 58 displaced starts | Full periphery MSE | Relative to assumed home |
|---|---:|---:|
| Assume same origin throughout | .011029 | — |
| Original flag / private map for those lives | .014093 | +27.8% [3.2%, 70.3%] |
| Exact transform, oracle only | .010271 | −6.9% [−12.0%, −2.4%] |
| Four-view learned proposal | .010777 | −2.3% [−5.7%, +3.2%] |

There were only eight affected independent map roots. A correct transform can be valuable. Rejecting the old map entirely can cost access to otherwise useful evidence. On the twelve false corrections the cost was +27.8% [7.1%, 62.1%]. Including all 2,800 eligible resets, where effects are identically zero for omitted trajectories, the learned proposal increased mean squared error by .0000222. The oracle reduced it by .0000172. Do not ship this matcher. It is a useful positive control for a controlled tracking-loss study. [Protocol](ORIGIN_READ.md) · [Paired effects](origin_read.json) · [Raw samples](origin_read.npz).
