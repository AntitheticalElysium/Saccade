# Phase 2 · The world revises places but rarely recovers a particular encounter

18 December 2026 · Frozen AP1 world 1, checkpoint 10 · 96 held-out persistent Classic worlds

**Partial pass. Keep the evidence store as an experimental reference. Hold Phase 3.** The learned reader improves current answers over the four-store comparison and passes both stability checks. It recovers only **7.0%** of the measured opportunity to recall a particular occasion. The information is available and the physical decoder can use it. Training this access mechanism with this mixture does not reliably select it.

![Current and earlier answers](questions.png)

[Plan](PLAN.md) · [Locked tests](LOCK.md) · [Controls](CONTROLS.md) · [How to reproduce](METHODS.md) · [Statistics](statistics.json) · [Predictions](paired.npz) · [Independent checks](verification.json)

## Did the experience require memory?

We collected 1.08 million actions in 216 new worlds. The splits were 96 train, 24 validation and 96 test, by entire world. Body and fast state reset at death. The archive and persistent world survive. The eye follows the published AP1 policy. The two new readers train through the real denoiser with a shared sensory archive and otherwise frozen world. Terrain labels are for analysis only. The test uses actual command and motion, short history and four matched draws from noise. Two paired training seeds. No invented scenes or supervised source choice.

The [test census](prevalence.json) covers 447,579 registered steps with eight frames of prior life history. Of 26,967,110 clear world cells, 1,145,522 are visible again after a gap longer than eight. Of these returns:

- 114,254 (9.97%) have a witnessed, still valid change. These correspond to 20,175 distinct changes. 52,015 returns cross a life boundary. Only 442 have just a single intervening observation from the moment the change was seen. We cannot infer broad one-shot competence.
- 1,030,479 are stable. Of these 19,659 were obscured at their most recent sighting. These challenge blindly using the last observation.
- 630 have a change the agent has yet to see and 159 have no earlier clear observation. The primary revision test excludes both.

We use **one first eligible return per change**, at most six per world. The 573 primary cases have a median of 80 prior observations, including 16 clear updated observations. The training schedules assign about 10% of the per-frame target weight to witnessed changes. The model has a reason to learn revision. Selectively recovering a past event is much rarer. Of 4,608 retrospective frames per fit, 1,356 and 1,427 eligible **cells** respectively disagree with the last clear answer in the end-of-world archive. These account for 3.98% and 4.22% of rehearsal weight, about **1% of the entire training objective by target weight**. These are exposure fractions, not shares of the realized gradient. [Actual training schedules](demand.json)

For the strongest historical test, both requests have the same camera, cell and incoming command. Only the preceding periphery cue changes. Both outcomes are in the same end-of-world archive. Every target is absent from the preceding eight views. A second geometry calculation verified all 568 questions and all 573 present returns. Every matched prompt identifies one unique past encounter, typically among 280 eligible observations. This is a deliberately favorable case of externally prompted recall. The ordinary world trajectory by itself rarely demands such a question.

## 1. Current estimates pass the locked test

| Group | N | No read | Four-store blend | Learned | Newest | Mean |
|---|---:|---:|---:|---:|---:|---:|
| First return per sampled change | 573 | 40.0% | 53.7% | **67.7%** | 81.2% | 40.9% |
| Different camera from first updated sighting | 564 | 39.8% | 53.6% | 67.7% | 81.5% | 40.6% |
| Previous evidence from another life | 227 | 40.9% | 47.8% | 59.9% | 82.3% | 37.8% |
| Last change ≥256 observations ago | 230 | 39.9% | 48.9% | 63.5% | 82.6% | 39.8% |
| Standard laws | 285 | 41.5% | 58.2% | 71.1% | 83.0% | 44.4% |
| Variable yields | 288 | 38.5% | 49.2% | 64.2% | 79.7% | 37.4% |
| Stable controls | 192 | 72.0% | 91.8% | **97.1%** | 97.1% | 97.3% |
| Stable behind a temporary obstruction | 191 | 75.4% | 93.8% | **96.8%** | 88.5% | 97.6% |
| Obsolete viewpoint panel | 95 | 38.4% | 50.0% | 67.9% | 87.4% | 34.2% |
| Same viewpoint panel | 94 | 60.6% | 71.3% | 80.9% | 84.0% | 78.2% |
| Passive change proxy | 90 | 7.8% | 37.5% | 68.8% | 78.9% | 36.1% |
| Single updated sighting panel | 83 | 69.6% | 74.7% | 79.2% | 88.3% | 73.5% |

Special panels are separately sampled and may overlap. The same-view panel avoids relying on just nine primary cases of that type. Passive is a proxy based on the transition and the command. The terrain probe on the real target scores 95.6% in the primary panel.

**Primary gains** are +27.66 percentage points against empty [23.08, 32.11] and +14.01 against the matched blend [9.68, 18.14]. Gains over the blend were +14.35 and +13.66 for the individual seeds. On stable places the gain is +5.27 points with a one-sided lower bound of +3.06. On the other 34,117 clear cells of those change cases it is +0.54 with a lower bound of +0.35. Both clear the −1 point margin. The bank check compares the old ridge and learned blend on the same independent evidence, without a full streaming rerun.

**Causal check.** Keeping only pre-change evidence at the target gives 11.9% correct. Keeping only updated evidence gives 86.0%. Reversing the assignment of evidence to time and camera-score slots there gives 46.1%, compared with 67.6% after reversing a similarly populated unrelated address, a 21.55 point gap [18.68, 24.50]. The other cells move only +0.01 points between the pre-only and post-only reads. With fast state removed the learned read gives 56.2% against 20.7% without a read. The answer really depends on the location's evidence.

**The strongest simple controls change the verdict.** Newest alone beats learned by 13.48 points [10.22, 16.78] on changes. On obstructed stable cases the sign reverses, learned wins by 8.31 [5.82, 10.85]. A plain mean is competitive there. The learned read has no general superiority. It still predicts the superseded answer 20.8% of the time on changes against 6.0% with newest. In a descriptive split where clear updates are <20% of all sightings, it scores 59.1% and gives 36% of the weight to the updated period. With a clear majority of updates it scores 84.7%. The latter split cannot isolate the cause.

**Which cases matter?** On 165 tree→grass changes even the empty arm gets 85.2%, so these alone make a weak memory test. On the 220 cases outside tree→grass and stone→path the empty arm gets 7.4%, blend 26.4%, learned 54.4% and newest 59.9%. The gain over the blend is much clearer in bright conditions (+20.81 [16.45, 25.07]) than in dim ones (+4.90 [−0.40, 10.18], split at light 0.5). On the 53 first-life change cases the estimated +0.47 is unresolved [−11.42, 11.50]. Later lives account for 520 of the 573 primary cases. [Transition breakdown](verification.json)

**Ordinary play.** Across 192 independently sampled frames, 11,514 clear cells, terrain accuracy is 97.85% learned vs 98.02% blend, −0.17 points [−0.49, +0.11]. Full periphery MSE is .01728 vs .01736, difference −.000086 [−.000863, +.000626]. On change frames it is .01864 vs .02208, while MSE on the changed cell alone is .0872 vs .1971 (.0641 newest). Only 72 ordinary clear cells in 15 worlds lack a prior clear observation. Learned 73.3% vs blend 76.4%, −3.12 [−8.20, 0.00]. This small group gives no safety assurance about novelty.

## 2. Distinguishing occasions fails

Joint correctness requires the earlier and later answers on the same fit and draw. 284 pairs across 95 worlds, median separation 1,601.5 observations. 260 pairs cross lives and 271 also match the incoming reward. The probe identifies both real observations in 93.3% of the pairs.

| Treatment | Both correct |
|---|---:|
| No cue / no evidence / newest alone | 0% each |
| Untrained reader | 4.75% |
| Learned reader | **3.74%** |
| Exchange the two cue associations at the target | 2.90% |
| Exchange two unrelated associations | 3.70% |
| Remove requested record at the target | 3.61% |
| Remove half the cue tokens | 3.74% |
| Equalize ages at the target | 4.05% |
| Leave only the two competing observations at the target | 10.87% |
| Force the correct observation through learned values | **51.19%** |
| Supply the correct cell alone | 53.52% |
| Supply the opposite cell alone | 0% (53.52% both reversed) |
| Raw nearest cue / full historical observation | 58.10% each |

**Why this is a failure despite a significant gain.** The learned reader beats cue denial by 3.74 points [1.83, 6.21] adjusted, +3.52 and +3.96 across fits. It reaches 7.0% of the 53.52 point opportunity. The rule required half. Its advantage over deliberately broken binding is +0.84 [0.26, 1.53], below the required 10 points. It does not reliably beat random initialization (−1.01 [−3.13, +1.18]). Removing the requested trace changes success by only 0.13 [−0.09, +0.40]. Removing cues makes answers identical within every matched pair. With cues the answer still stays the same 67.4% of the time. Earlier answers are 16.8% correct vs 62.1% for later ones. The broader 380-pair panel gives 6.2% joint success. Conditioning on both real observations being probe-readable gives 3.9% on the matched test.

**What fails.** The learned reader assigns 2.27% of its final-step weight to the requested encounter on average. The requested record is top on 7.5% of reads. Even with just two competitors at the focal address it gets 69.9% of the mass but only 10.9% paired accuracy. Forcing it to 100% through the same learned values yields 51.2% [45.47, 56.77]. Removing age alone adds 0.31 points [−0.13, +0.79]. The evidence is usable. The combined score and averaging rule usually do not deliver a sufficiently specific answer. A generic increase in cue strength impairs present prediction in the [validation stress test](VALIDATION.md). That localizes a failure in this trained system. It does not rule out a better teaching distribution, different learned access or joint adaptation.

## 3. Repeated requests did not demonstrate an advantage here

On current changes, 67.67% vs 66.86% for the separately trained restricted arm, +0.81 [−0.65, +2.31], with opposite signs across fits. On paired recall, 3.74% vs 3.52%, +0.22 [−0.55, +1.00]. Forcing the unrestricted weights to repeat their first request costs 21.95 points on changes. That manipulation also removes later processing. Keeping the same depth but forming each request without prior answers in the same diffusion step costs only 0.39 [−0.20, +1.00]. The large ablation would have misattributed depth to feedback. Neither task requires a multi-link search.

The four fits ran for 1,152 updates each in 980 seconds total, with both arms fitted in the same process per seed. Acquisition took 273 seconds for simulation and 858 for encoding. The four-draw held-out comparison took 1,870 seconds, peak 1,215 MiB GPU allocated. These costs describe a frozen diagnostic harness, outside the training budget estimate for a new AP1.

## Decision

Preserve separate observations, retain the current reference and keep the existing world unchanged. Do not move this reader to belief or the eye yet. The next discussion should separate **which occasion** from **how much evidence to pool**. The clean test is whether the same experience can teach selective access and integration under a learned request, with enough training weight on incompatible answers. Keep evaluation on partial cues and ordinary controls. No hand-coded switch, target ID or permanent write rule follows from these results.

All intervals resample whole worlds. The three primary gains use 98⅓% intervals, other contrasts descriptive 95% unless labelled one-sided. Results concern these two fits. This is an intervention inside an existing physical predictor. The test cannot reject the whole shared-memory architecture or demonstrate emergent use by a policy.
