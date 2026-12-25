# AP1 world 1 · What gets through to a decision?

**Keep v3521 and the four place stores.** The eye learned to track a moving threat. The place read changed which route a forecast judged passable. The largest remaining dream failure was departing from plausible movement paths even while the generated camera and the internal location agreed. Only the game engine supplies the true outcomes in these tests. There is no AW1 policy here.

[Plan and amendments](PLAN.md) · [Reproduction](REPRODUCE.md) · [Paired data](paired.npz) · [Input hashes and checks](verified.json)

## One continuous training run, four releases

I checked 25.6M training rows, 15,625 log entries for world updates, the guard results and all ten numbered checkpoints. They agree on the releases, versions, served weights, acquisition mixture and time. None was forced. Each row below ends a 2.56M-frame interval. The training column is what the world actually saw **before** that checkpoint's decision. The candidates were separately evaluated at 100% learned on the same 1,024 DEV moments from 256 games. A hit means a sharp 3×3 window included the zombie. The training statistic counts visible zombie instances using S0 slot labels. The DEV snapshot uses the visible grid after resolving overlapping agents. The panels have different composition.

| End | Trained with | Actual training hits | Candidate | Candidate hits on DEV | Official visual mean | Lower 95% | Decision |
|---|---|---:|---|---:|---:|---:|---|
|10%|Uniform|13.8%|396|17.8%|+.025527|+.021354|Failed termination|
|20%|Uniform|13.7%|1021|29.2%|+.069380|+.059980|Released|
|30%|1021|35.8%|1646|83.4%|−.002035|−.004384|Failed visual and ordinary reward|
|40%|1021|36.0%|2271|81.7%|+.002649|+.000709|Released|
|50%|2271|60.7%|2896|85.4%|+.002771|+.001297|Released|
|60%|2896|65.9%|3521|79.1%|+.001985|+.000701|Released|
|70%|3521|61.3%|4146|82.8%|−.000804|−.002185|Failed visual|
|80%|3521|60.9%|4771|83.6%|−.002589|−.003810|Failed visual|
|90%|3521|61.1%|5396|84.9%|−.001037|−.002158|Failed visual|
|100%|3521|60.8%|6021|50.6%|+.000595|−.000286|Failed visual|

![Per-centre probabilities on shared real observations at the ten checkpoints](evolution.png)

- Conditioning each candidate on an identical uniform look history isolates the proposal. The map shows mean probability over situations. A broad map can come from following different things on different frames. Orange marks the player-centred window. Status coverage means any intersection with the bottom two rows.
- The trained eye controlled 80% of the mixture after 5.12M frames. At inference the distribution is fully learned and still sampled. No guarantee of a particular crop. The served policy was stable over the final 10.24M frames. On the last world its probability of covering a zombie on the matched snapshot was 78.7%, versus 50.6% under v6021.
- Candidate drift came primarily from learning the head late in training. From checkpoints 9 to 10, applying the previous head to the updated world changed the distribution by 0.032 mean total variation. Changing the head on the same final inputs shifted it by 0.645. The mean effective number of windows per frame rose from 10.8 to 24.2. By contrast, v3521 made one window most probable on individual observations with a mean peak of 32.5% when released, yet its most frequent window averaged only 3.6% over scenes.
- These are observed changes in a single training trajectory. Four late visual rejections alone would have hidden substantial continuing changes in the head.

[Training trace](trace.json) · [Site census](teaching.json) · [Head × world](panel.json) · [Conditional coverage](targeted.json)

## What the eye learned

The world provides coarse tokens, previous action, belief and spatial record to its look pass before any new crop. One learned look token pools the choices. The two outputs estimate centred counterfactual gains for joint reward and continuation, and for future sharp visual prediction. Their normalized scores are added, divided by 0.125 and sampled. The full future labels and the simulator are unavailable to this decision.

The first packet landed at frame 790,528 and the first fit was 700 optimizer steps on 608 all-window examples at frame 942,080. The later packets contributed 16 new sites with four randomly selected looks and four steps each. I reconstructed 96,928 labelled sites (80,918 distinct game/time pairs), 24,780 optimizer steps and a further 40,000 sites and 10,000 optimizer steps after the last release. Every subsequent fit draws half its examples from the same 608 early sites. Their target scales stayed at 0.05690 and 0.003842 throughout. Mean, standard deviation, targets and anchor features were bitwise fixed. The anchor MSE kept declining, from 0.93/0.86 at checkpoint 1 to 0.85/0.79 at 10. Logged loss mixes new sites and anchor, on a moving teacher. It cannot establish generalization.

The original site sampler was replayed with the same seed and episode order. I checked all training episode reward and termination arrays against the loader, every stream UID and the original uniform tape through 5.12M frames. The selected sites are reconstructed because their individual IDs are absent from the training log.

| Teaching half | Sites | Terminal | Nonzero reward, still alive | Zombie in view |
|---|---:|---:|---:|---:|
|Uniform|48,464|173|3,180|16,734|
|Outcome-stratified|48,464|14,704|28,562|33,107|

A zombie was in view at 14,207 of the 14,877 terminal sites (95.5%), against 33.7% on quiet sites. This is a mechanism for learning a threat preference without explicit labels. To test the influence of each learned output I recombined the logits on identical final-world inputs and evaluated every possible current look. This intervention changes selection only. It cannot identify what retraining with a different sampler would learn.

| Scores used from v3521 | Zombie hit on 512 enriched contexts | Next probe visual gain, 128 interior | Joint gain on 133 nonzero, nonterminal events |
|---|---:|---:|---:|
|Uniform|15.8%|0|0|
|Visual alone|24.7%|+.000893|−.0320|
|Outcome alone|83.8%|−.001198|+.0983|
|Both|81.7%|−.000202|+.1048|

Visual log likelihood is per RGB value, joint is per event. The columns are different scales. The visual-positive and event-positive choices sometimes compete. On the same scenes swapping **only** the visual channel of v3521 for v6021 moved gaze by 0.235 total variation. Swapping only the outcome channel moved it by 0.561. Scoring a common random subset of four windows with the 4-window and 49-window scene summaries preserved the winner within the subset on 97.1% (v3521) and 94.1% (v6021) of 512 sites. This tests pooling sensitivity, not the sample efficiency of four-label training.

[Channel interventions](attribution.json) · [All-window rescoring](local_visual.json) · [Training sampler](../../../saccade/predictive_eye.py) · [Credit computation](../../../saccade/gaze_credit.py)

### Actual S1 gaze

On 304,898 post-initial observations the published eye repeated its last centre 17.0% of the time. Independent draws at that game's spatial frequencies would repeat about 3.7%. 10.8% of its windows touched the status rows. For each visible cell, the baseline below is the exact probability under the empirical fixation frequencies of its own episode, removing synchronization with the scene.

| Target | Published | Within-episode shuffle |
|---|---:|---:|
|Zombies|72.0%|19.2%|
|Zombies within two cells, Chebyshev distance|91.3%|26.1%|
|Arrows|27.7%|17.9%|
|Cows|13.2%|14.3%|
|Skeletons|12.0%|12.1%|

Zombie coverage was 80.4% by day and 63.6% at low light (cut at 0.5). On 16,545 transitions with a fixed camera and one visible zombie moving one cell in the same simulator slot, 85.2% covered its new position versus 70.8% repeating the previous crop, +14.46 points [13.88, 15.04]. Slot continuity is an identity proxy. This is scene-dependent following, with no evidence here that the eye anticipates the future position.

[Actual gaze](attention.json) · [Tracking control](tracking.json) · [Example selection](illustrations.json)

## Qualification and false alarms

The official qualification warms up for 32 looks, compares 32 own looks against a uniform trajectory with three reciprocal tape pairs on monitor, and scores reward and continuation on each transition. The visual guard reads one future probe on the final look of each interior window, 362 distinct interior episodes × 6 draws. Ending visual is logged only. Neither side uses place reads. All five one-sided 95% lower bounds have to reach −0.0002 for vision or −0.01005 for each outcome. They test allowable degradation relative to uniform. They do not rank the candidate against the previously released eye.

At 100% the visual lower bound missed by 0.00008568. The positive point estimate cannot rule out more harm than the allowed margin. The preceding three rejections also had negative means. I would keep the rule for now. The incumbent can stay deployed as its inputs and the world change, without being requalified.

I ran a paired head-to-head on final AP1 with a separate DEV panel, 128 interior and 64 ending episodes, two common tapes, CPU precision. Each arm acquired its own looks. These are changes in log likelihood, higher is better. Intervals are paired 95% by game.

| Score | Published vs uniform | Candidate vs uniform | Candidate minus published |
|---|---:|---:|---:|
|Interior visual|−.00043|+.00072|+.00115 [−.00088, +.00321]|
|Reward when zero|+.00264|+.00132|−.00132 [−.00658, +.00375]|
|Reward when nonzero, alive|+.16223|+.13089|−.03134 [−.06285, −.00215]|
|Continue|−.00200|−.00199|+.00001 [−.00032, +.00028]|
|Terminate|+.51942|+.43862|−.08080 [−.15054, −.02816]|
|Joint, all|+.02486|+.01974|−.00512 [−.01104, +.00056]|

Both would miss the visual threshold on this smaller test. The visual sign versus uniform flips between the two tapes for each eye. It is underpowered for recertification. Both tapes favor the incumbent on nonzero rewards and deaths. The single-look test over all 49 choices and a common history also failed to show a v6021 advantage. Its ordinary visual gain with memory was −.00161 vs uniform, compared with −.00020 for v3521. Omitting the stores gave −.00175 and −.00014 respectively. One-look scoring and a rolling qualification are different interventions. No definitive explanation of the missing margin follows from the stores.

The eventual death gain comes with earlier false alarms. Among transitions where the player survived, 91% of the published eye's extra continuation loss on this **ending-enriched** panel came from the 31 transitions before the deaths. Ordinary loss increased by .00027 [−.00042,+.00099], versus .00556 [.00346,.00796] in the final sequences. On the S1 tape just before 1,004 deaths the eye included the player 86.6% of the time and the health cell zero times. At the 133 terminal decision sites with a visible zombie, averaging over all current crops showing that zombie improved termination log likelihood by .290 versus uniform. Averaging crops showing health improved it by .048. This does not isolate the role of previous health sightings.

**Decision.** Keep v3521 for this world. At future releases evaluate both heads on the same current world against the common uniform reference, log their paired difference, and use more paired draws when inconclusive. Retain performance near death as a separate diagnostic. Treat fresh versus fixed replay and target scaling as training hypotheses. No evidence yet warrants replacing the heads, forcing publication or dropping visual credit.

[Independent qualification](qualification.json) · [Risk split](risk.json) · [Existing S1 scores](../20261216_s1_dissection/RESULTS.md)

## Does the gaze change a choice?

256 states from distinct DEV games. All are four-step approaches to one or more previously seen cells, 128 enriched for a recorded nonzero reward. The simulator executed all 17 actions at each state under eight new shared random keys, after verifying the recorded action on the original key. 138 states discriminated between actions by expected immediate reward. Those are the denominator for reward choices. Counterfactual reward forecasts may be out of distribution. A best action can be tied. A greedy one-step diagnostic cannot establish return in the game.

**Change just the present observation.** Under 32 identical uniform history observations, enumerate the agent's actual forecasts for each possible crop and integrate the policy probabilities. Uniform led to a best action on 58.3%, v3521 59.5%, v6021 58.8%. The v3521 gain is +1.24 points [−0.24, +3.21]. Even selecting the best crop after seeing the answer would reach only 63.8%. In 68/138 states all looks gave a best action, in 50/138 none did. There were only 20 states where a look could change optimality.

**Change the whole observation history.** I replayed each real history from game start. The final gaze was either the actual S1 sample or the uniform sample. Both occurred in their factual histories. Crossing fixed tapes is diagnostic and does not recompute a new policy from the switched history.

| History | Final look | Best action |
|---|---|---:|
|Uniform|Uniform|107/138|
|Published|Uniform|110/138|
|Uniform|Published|112/138|
|Published|Published|115/138|

The diagonal difference is +5.80 points [0.75, 11.03]. The two partial effects individually include zero. Mean absolute forecast error over all actions dropped from .0459 to .0309. The gain in chosen reward was only +.00109 [−.02158, +.01875]. Eleven gains were +.2 each. All 11 involved moving with a zombie in the sharp crop. Three losses were −.80, −1.00 and −.25. At game 1001, step 172, moving right missed making a stone sword. At game 386, step 88, placing a furnace lost to interacting. At game 229, step 227, moving down lost to interacting. These are actions and rewards returned by the model and engine. The data do not identify a conscious intent. The 32-frame and full-history panels have different warm-ups and eye sampling, so the difference between their absolute success rates is not the effect of a longer gaze history alone.

[Counterfactuals](decisions.json) · [History](history.json) · [Every changed payoff](outcomes.json)

## Does the place memory affect action information?

The model reads its stores after making the current reward forecast. Its way to affect subsequent choices is through the scene it generates and the belief and movement prior that see the scene. I held the full real starting state constant, including Mamba, S4D and cached context. The last 64 real views contained an adjacent destination at the upcoming fork, absent from the last eight real frames. Each branch then imagined four commands. I tested 160 roots, all 138 informative reward trials plus 22 others. The task enriches for old places and decisions. Free motion used the calibrated auxiliary prior below.

| After four imagined steps with sampled motion | Intact | Prior-only reads | Paired change |
|---|---:|---:|---:|
|Correct terrain on 167 unoccupied returning destinations|94.6%|69.5%|+25.1 pp [18.8, 32.0]|
|Passability of the 192 destinations|82.3%|66.1%|+16.1 pp [10.4, 22.3]|
|Choose an open direction, 102 mixed cases|85.3%|78.4%|+6.9 pp [0.9, 14.0]|
|Best immediate reward, 138 decisions|53.6%|50.0%|+3.6 pp [−1.4, 9.0]|
|Reward forgone relative to the best available|.191|.243|−.052 [−.099, −.009]|

The motion choice uses the highest probability of moving across four commands. The reward choice uses the model's own outcome forecast after Mamba over all 17. The cost advantage also holds for the 137 discriminating states on which both branches survived. With sensed approach steps, reward forgone was .191 vs .240. Occupied return cells remain poor at 16% passability accuracy with or without the stores in the free branch (25 cells). These results apply to a branch with an identical real prefix and different access to past evidence during imagination. They do not show that an acting motor policy exploits these quantities.

**Content control.** I repeated the sensed branch with an intervened read. Only the returning destination slots were replaced by the empty store's read as they came into view. In the paired control I replaced the same number of other slots, preferring similar age and distance from the centre. This geography is used in the evaluator only. 731 pairs, 7.7% more squared content removed in the destination arm. This is count-matched and approximately matched for strength. Untouched replay reproduced every movement and reward prediction exactly.

| Sensed approach | Full | Other slots removed | Destination removed |
|---|---:|---:|---:|
|Choose open direction|87/102|87/102|78/102|
|Passability on destinations|84.4%|84.9%|71.9%|
|Passability on other directions|89.5%|89.5%|89.5%|
|Reward forgone|.191|.194|.211|

Removing destinations compared with other slots cost 8.82 points [2.86, 15.12] in open choices and 13.02 [7.90, 18.27] in destination accuracy. The specific increase in reward forgone was .018 [−.005, .047]. Thus the movement evidence is localized. The broader reward gain could require the rest of the remembered scene.

[Memory experiment](approach.json) · [Slot-specific intervention](specificity.json)

## What happens when the camera has to come from the dream?

AP1 does not package a calibrated dream motion head. I adapted the previous five-prototype predictor to the frozen AP1 encoder, using only 60,061 TRAIN steps, selecting epoch 5 on another 7,210 TRAIN steps by categorical log loss. Expected correctness on 6,288 real directional commands from 64 DEV episodes was 97.60%, including 97.32% on 1,362 blocks. No world parameters changed.

I reused the earlier 192 DEV games, their 96-view prefixes, 15 recorded commands and 64 fresh simulator continuations per game. One matched model draw per root. The sample drives the position, place read, temporal rotation, imagined look and write. The camera was measured independently by raw peripheral and terrain-class registration. Even the real observations register at 97.8% by their conjunction. Camera readings are imperfect proxies.

- At steps 1, 4, 8 and 15 the exact recorded position was reproduced by 98.4%, 91.1%, 78.1% and 58.9% of sampled paths. Feeding the predictor the corresponding real views throughout reached 84.4% at step 15. Internal per-step agreement of both readers with the applied displacement was 97.85%. At the endpoint both readers' integrated paths matched the applied path endpoint on 85.9%.
- All 86 first departures were directional commands. Both readers agreed with the sampled move on all 86, and throughout the path to that point in 78. Only three departures were at step one. For 46/86 at least one fresh game took the same move after matching the earlier recorded displacements while alive. This does not require identical earlier scene content. No support in 64 draws does not prove impossibility.
- Counting departures through termination, AP1 diverged from the recorded movement path on 85/192 (44.3%) vs 22.7% for new simulator draws, excess 21.5 points [15.5, 27.8]. With independent futures as the reference the figures were 43.3% vs 24.0%. In 150 games with all commanded destinations inside the initial observations the live rate was 36.7% vs 22.0%. Across 40 games with some unseen destinations, 75.0% vs 26.6%. Two games had no directional commands.
- Of 40 unsupported first departures, 11 were outside the observed prefix, six on changed terrain, 22 on previously stable terrain seen within the final eight real observations and one on older stable terrain. A stable underlying terrain label does not mean stable occupancy.
- Replaying the saved inputs reproduced every motion draw. Substituting the preceding recorded peripheral token at the attempted destination restored 52/86 departures, including 20/40 unsupported ones. The opposite cell restored 2/86. The whole real frame restored 61/86. Replacing the destination also spoiled 6/1,000 previously correct commands up to first departure. This is an oracle diagnostic of the local signal used by the prior. It is unavailable to the agent.
- Place reads improved terrain agreement at returning pre-branch coordinates from 54.6% to 89.6% and position agreement from 54.7% to 58.9%. The recorded-terrain comparison uses geometric footprint, regardless of occupancy, and includes paths after drift. Supplying real movement raised it to 95.6%. These are separate from the clear-cell S1 figures.
- The counterexample matters. Mean absolute error of the 15-step reward forecast sum versus the average simulator return rose from .2793 with prior-only reads to .2989 intact, +.0196 [.0011, .0402]. The 15-step value uses expected immediate rewards up through the sampled terminal step. Geometric tests also report fixed-horizon results after a terminal draw. The planning advantage over longer horizons remains unproven.

[Prior](prior.json) · [Trajectories](paths.json) · [First-error interventions](where.json)

## Interpretation limits

One world seed, multiple comparisons, no multiplicity correction. All intervals describe uncertainty over games within these panels. Some panels share games. The 192-game draw evaluates this world and this separate motion predictor together. The active and uniform histories compare use on an already trained model. Neither comparison isolates a from-scratch training effect. Claude's full uniform S1 replay and historical panels were separate work and are not inputs to the above decisions.
