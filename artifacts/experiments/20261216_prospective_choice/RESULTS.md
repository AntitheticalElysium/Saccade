# Prospective retrieval can improve a real decision

Frozen Craftax AP1 world 1, ckpt_10. The eight offered plans all end in an interaction. This changes the question from “how far can I walk?” to “what is likely to happen if I go there and act?” The earlier walking experiment remains a weak result. It gave 53.2% versus 52.4% arrival with visible evidence held, and no positive reward evidence. [Earlier study](../20261216_aw1_readouts/RESULTS.md)

[Protocol with amendments](PLAN.md) · [World and eye audit](DIAGNOSTICS.md) · [Reproduction](REPRODUCE.md) · [Paired data](paired.npz) · [Checks](verified.json)

## Main finding

Across **3,027 ordinary decisions in 1,009 DEV games**, the prospective readout raised discounted five-step simulator reward from 0.26590 to **0.27870**, +0.01279 [0.00735, 0.01828]. This is a 4.8% relative increase and a 17.3% reduction in reward forgone against the best of the eight offered plans. The share of best or tied-best decisions rose from 71.94% to 74.56%, +2.62 points [1.66, 3.62]. The best-plan comparison uses the mean of the 16 available simulator tapes per option. The raw paired reward is the primary measure.

```text
Actual history through the decision
    ├── sight, sharp glimpse, light and record ──┐
    ├── corrected pre-command belief ────────────┼── score each proposed sequence
    └── place memory, current position ──────────┘               ▲
                                                                │
Proposed actions → estimated future poses → read existing stores ┘
                                                 │
                                    No predicted writes

Select sequence by expected reward → execute in the actual simulator
```

The motor system needs to learn what an observation means for a proposed outcome. The choice of destination can change while the current observation, policy history, stored map, feasible routes and number of proposals are all held fixed.

## A concrete case

![Two alternatives from the same game](example.png)

In DEV episode 40 at step 48 the last direct sight of this water was 31 frames earlier. The right-then-down route ends facing sand last seen 30 frames earlier. Both destinations are offscreen and both routes permit all four movements. All three visible-only fits preferred right, then down three times and interact. The three selected fits with prospective retrieval all preferred four steps down and interact. The resulting +1 is the drink achievement. All 16 simulator tapes gave the same 1 versus 0 reward contrast.

I exchanged only the retrieved terminal values for those two alternatives. Support flags, current observation, route and the rest of the decision inputs remained fixed. The mean score of the water route went from +0.274 to −0.017 and the sand route from −0.017 to +0.266. **All three fits reversed their choices.** The same trained readout with both prospective values removed selected sand on mean scores. A separate reprojected-vision baseline described below also found water. This episode shows causal use by the selected head. This is a deliberately selected illustration of a gain. It was the first ordinary case in index order with different first actions, both approaches succeeding on all tapes, a chosen endpoint last seen over eight steps ago and a gain greater than 0.8. Among 67 such route pairs before the reward filter, five were gains larger than 0.8. It cannot establish how frequently the agent seeks water or which internal feature encodes water. [Values and coordinates](example.json)

## What was held fixed

- A single frozen AP1 world, four existing place stores with the issued action sequence withheld at a decision, and the acquired look history. The supervised model inputs are sensory latents, previous commands, S4D, corrected belief and readouts of those stores. The poses are relative to the episode start. We neither update the map from imagined frames nor render a hypothetical sensor view to score a plan.
- Every option consists of four movements and an interaction. Four are straight and four turn once. The plan library is supplied, so it does not test autonomous plan generation, choosing when to interact or unrestricted action selection. The motion alphabet is empirical. Estimated addresses use the modal displacement conditional on the attempted trajectory working. Actual collisions, moving creatures and other events are all left to the simulator. Policies get integrated displacement and observed feedback through the learned state. Hidden simulator coordinates, object identity, inventory and future outcomes are unavailable at choice time.
- Three random decision times in every DEV game from steps 16 through min(255, length−5), no terrain or payoff selection. A separate 3,002 starts from 1,003 games overrepresent opportunities for memory. They require multiple visibly clear approaches and earlier evidence about at least one site beyond the screen. This uses simulator geometry and terrain for test construction. The ordinary panel is the primary result. No FINAL games.
- Exactly the same 16 independent continuations per state for every proposed sequence. Actual simulator reward through termination, discount 0.997, no bootstrap. Outcomes averaged within a decision. Scores are averaged across three independent fits after each makes its decision. 95% paired intervals use 2,000 game-level resamples. They quantify variation across games with one frozen world and these fits. No correction across the exploratory contrasts.
- **Training budget.** 16,704 TRAIN decisions in 1,400 games, paired branches under two simulator random tapes. Another 2,866 in 240 disjoint TRAIN games with eight tapes select checkpoints and methods. Each paired predictor minimizes relative plan-value error plus absolute error and auxiliary predictions of movement and per-step outcome. The winner per family was locked by mean reward on ordinary calibration starts before DEV comparison. [Selection](selection.json) · [Actual game replay](engine.py) · [Frozen queries](encode.py) · [Scorers](decide.py)

## Reward and intervention controls

| Model or intervention | Ordinary | Extra memory opportunities | Restricted to visibly clear approaches on extra starts |
|---|---:|---:|---:|
| Uniform across offers | 0.10647 | 0.07745 | 0.03888 |
| Full visible route, belief, record, previous commands | 0.26590 | 0.25204 | 0.05682 |
| Also supply current place read | 0.26599 | 0.24707 | 0.05517 |
| **Address transferred from the learned motion readout** | **0.27870** | **0.27543** | **0.09593** |
| Learned attention over recalled future-view tokens | 0.27922 | 0.27170 | 0.09838 |
| Selected readout deprived of prospective evidence | 0.26218 | 0.24627 | 0.05318 |
| Same readout given another plan's prospective evidence | 0.21509 | 0.18067 | 0.03207 |
| Best of eight after seeing simulator payoffs | 0.33970 | 0.34122 | 0.13868 |

The address predictor was selected on TRAIN and stayed primary, even though the learned attention score was slightly higher on ordinary DEV. Its three gains over visible were +0.01570, +0.01506 and +0.00761. Its paired gain over current memory alone was +0.01271 [0.0075, 0.0182]. On 620 games outside both the earlier 192-game and 256-route panels, the gain over visible was +0.0130 [0.0068, 0.0197]. This latter test excludes overlap by game with those two studies, though all games are in the development split.

The result reflects a large number of small, mixed changes. The three fits changed plans 1,683, 1,780 and 1,908 times. Payoff wins were 342, 334 and 381, losses 240, 269 and 297. Many changes tie. Just two-thirds of all ordinary decisions admitted any reward advantage between the options. A policy optimized for five-step reward can trade off longer-term safety or choose poorly between tied moves.

**What produced the gain?** The final interaction accounted for +0.01266 undiscounted [0.00735, 0.01804]. The preceding four steps added +0.00029 [−0.00078, +0.00133]. The death-rate change was +0.00032 [−0.00086, +0.00163]. Walking distance, damage avoidance and reward answer different questions. Removing only the terminal memory cost 0.01382 [0.00947, 0.01817]. Removing only the preceding movement-site memory cost 0.00162 [−0.00036, 0.00351]. Exchanging only terminal values among matched supported alternatives cost 0.01328 [0.00970, 0.01705]. The predictor can be actively misled by a wrong read. [Attribution](attribution.json)

**Where did the payoff come from?** I partitioned every actual trajectory after the choice without selecting winners. Reward contributions add up over *all* ordinary starts. Fully completing the approach to an offscreen site previously covered by the sensor happened on about 18.5% of trials under both controllers. Yet the discounted terminal contribution of these sites rose from 0.00983 to 0.03638 per decision, gain +0.02655 [0.02141, 0.03186]. The share from endpoints last seen more than eight frames ago was +0.01596. Some of the improvement was spent giving up easier visible interactions.

| Contribution to total reward, across all decisions | Change |
|---|---:|
| First four movements | +0.00029 |
| Final interaction inside the original view | −0.01508 |
| Final interaction outside it after an incomplete approach | +0.00442 |
| Offscreen planned endpoint visited by the sensor before | +0.02655 |
| Offscreen planned endpoint never covered before | −0.00338 |
| **Net** | **+0.01279** |

Visibility here refers to the original camera footprint, independent of foreground occupancy. The partition uses the attempted direction at the last movement and actual measured translation through the approach. It describes where the reward was realized. The memory removal and exchange tests address causality. [Trajectory decomposition](payments.json)

**Does it influence the first movement?** Yes in this library. Hold the visible controller responsible for completing each selected first command using the available suffixes. The advantage remains +0.00652 [0.00164, 0.01169]. With uniform compatible suffixes it is +0.00485 [0.00039, 0.00943]. An optimistic control choosing the best compatible suffix under eight simulator tapes and evaluating on the other eight, in both orders, gave +0.00729 [0.00283, 0.01223]. No feedback or further choice in the middle of a five-step plan was allowed in these tests.

**An important restriction.** Within the ordinary starts, the gain was +0.01486 [0.00872, 0.02126] where any nominal endpoint had been seen over eight steps earlier. In the other 539 starts it was +0.00323 [−0.00876, 0.01445]. Previously observed endpoints drive the strongest evidence, as expected. [Full scores](decisions.json)

## Can watching real play alone teach this?

The main predictor learns from branched TRAIN continuations. To test whether these are essential, I separately trained a local predictor on 38,324 recorded interactions. Its inputs are the earlier corrected belief at the interaction, lighting and the perceived contact token. A mapper trained on 200,448 ordinary pairs reconstructs what a current read is likely to look like. It learns by comparing the read at a position with the actual observation. Both use only TRAIN experience. No counterfactual game outcomes are used for training or choosing this model.

For scoring, integrate the possible move/stay outcomes of the first four actions using the prior movement-readout experiment and the learned sensor geometry. Estimate the final interaction using the actual visual evidence wherever available and a reconstructed token from the projected place read for an offscreen site. The comparison replaces the latter with a learned missing-input estimate. It uses a body state held fixed over a short horizon, last commanded direction as a proxy for contact, and a fallback movement probability of 0.5 when a site has no evidence. These simplifications restrict its generality. It estimates terminal value, and is judged on the same full return as the primary arms.

| Recorded-experience training | Sight only | Sight plus prospective content | Difference |
|---|---:|---:|---:|
| Ordinary | 0.23272 | 0.25101 | +0.01829 [0.01398, 0.02264] |
| Extra opportunities | 0.20812 | 0.23985 | +0.03173 [0.02474, 0.03870] |
| Clear approaches | 0.04324 | 0.08540 | +0.04216 [0.03447, 0.05035] |

Every fit improved. The first movement still improved with a common visible follow-through (+0.01045 [0.00654, 0.01461]). This is evidence of benefit without branch supervision. **It does not beat the stronger branch-trained visible baseline of 0.26590.** It also uses measured motion, sensor calibration, a proposed set of actions and a separate objective for contact value. Learning such a planning policy by imitation alone remains untested. [Passive test](passive_dev.json)

## Capacity and combinations

Averaging the three selected prospective scores before choosing yielded 0.2874 versus 0.2729 for an ensemble of all six visible and current-memory heads, +0.0145 [0.0084, 0.0209]. A secondary linear combination of centered scores, learned by ridge regression on calibration games only, gave 0.29495 against 0.27834 for the corresponding ensemble without future memory, +0.01661 [0.01110, 0.02270]. This last result costs more and does not establish that a larger deployed controller is needed. [Robustness and secondary scores](robust.json)

## Do the queries need an explicit contact location?

**No, for this test.** The two main prospective scores take support bits at two sites inferred from a movement probe. I removed both these flags and *all* indexed route inputs in a separate comparison. I used only AP1's location calibration to project the complete visible scene into each hypothetical final view. Both scorers receive the projected sensory field, corrected current belief, record, current place information and candidate commands. The second also receives the four stores read at that proposed pose. Two action-dependent attention heads learn how to use the contents. They see no designated position to examine. This comparison was added after seeing the first results and uses the same DEV panel.

| Whole-view test | Ordinary reward |
|---|---:|
| Projected current view | 0.2606 |
| Projected current view plus full prospective field | **0.2735** |
| Retain prospective values only for locations visible now | 0.2592 |
| Retain only the offscreen prospective values | 0.2684 |
| Deactivate the prospective field in the same model | 0.2547 |
| Supply the wrong proposed view | 0.1698 |

The matched gain was +0.0129 [0.0080, 0.0180] with positive differences in all three fits. Withholding offscreen recalled values from the trained model cost 0.0142 [0.0102, 0.0184]. Withholding only the already-visible values cost 0.0051 [0.0016, 0.0091]. These effects need not add because the same model can use the two sources together. The share of best or tied-best choices rose from 71.0% to 73.4%. On the visibly clear subset, reward went from 0.0739 to 0.0962, gain +0.0223 [0.0166, 0.0284]. This is the strongest rationale for keeping a learned field query in the design. It removes the need to hand the policy a set of contact indices. The camera model, nominal position projection and the offered trajectories still have to generalize. [Comparison and interventions](reprojected.json)

### How this connects to the literature

[Direct Future Prediction](https://arxiv.org/abs/1611.01779) separates predictions of measurements from preferences over outcomes. [Composable Action-Conditioned Predictors](https://proceedings.mlr.press/v87/kahn18a.html) and [BADGR](https://arxiv.org/abs/2002.05700) motivate learning the consequences of a proposed sequence from experience, including outcomes that geometry alone cannot score. [Cognitive Mapping and Planning](https://arxiv.org/abs/1702.03920) provides a precedent for spatial representations that support future choices. These precedents motivated the matched tests. The gains above are measurements of Saccade, with the limitations of this camera and this action library.

For a rover, the transferable principle is to condition a query into existing memory on the distribution of future body states under an intention. Reading an actual store at a proposed viewpoint must not write a synthetic observation back into lived experience. This implementation takes a modal trajectory and uses AP1's translating camera. A physical rover needs uncertainty over egomotion, depth, occlusion, perspective and an explicit time budget. No hardware transfer or unrestricted policy has been tested.

## Does a five-step advantage accumulate?

To test that separately, I started the same frozen system from 192 full-lifetime histories used in earlier dream work, switched to fresh paired simulator randomness and let each controller choose among the eight sequences **again after each five steps**, up to 25 real steps or death. The eye acquired its own looks. Each controller used the mean prediction of its three fitted heads. The underlying world and stores received only observations and displacement from the corresponding real trajectory. In all live checks, after a death further rewards are censored. Other lanes continue.

| 192 full-history starts | Without prospective read | With it | Paired gain |
|---|---:|---:|---:|
| Address, first five steps | 0.2002 | 0.2095 | +0.0093 [−0.0165, +0.0376] |
| Address, remaining steps | 0.1387 | 0.1235 | −0.0153 [−0.0852, +0.0498] |
| Address, total | 0.3389 | 0.3329 | −0.0060 [−0.0761, +0.0627] |
| Whole view, first five steps | 0.1858 | 0.2141 | +0.0283 [+0.0036, +0.0566] |
| Whole view, remaining steps | 0.1579 | 0.1586 | +0.0006 [−0.0723, +0.0798] |
| Whole view, total | 0.3437 | 0.3726 | +0.0289 [−0.0451, +0.1122] |

The unmodified current-place controller earned 0.3638, and giving the address controller the wrong future evidence earned 0.2754. Neither contrast against the primary visible baseline was conclusive. Both tests have one fresh simulator tape per game. The whole-view comparison includes the same current-store and projected visual information on both arms. For the main address comparison the reference is the original full visible-route baseline. These numbers are separate from the one-decision estimates.

There is a warning on hazards. Under the primary address method 29/192 games ended, versus 21/192 on the visible arm, difference +4.17 points [1.04, 7.81]. Ten deaths unique to the address method started between steps 135 and 198. Two deaths occurred only under visible. Both projected whole-view arms experienced 23 deaths each, in partially different games. Changing command sequences can expose a body to different threats. This observation alone cannot assign cause to the eye, light or memory. [Address controller](play.json) · [Whole view](replay.json)

### Larger checks at a common point in the game

The initial mixed panel left sizable uncertainty and a concern about death frequency. For a more precise test I fixed the time within the game, using all DEV episodes reaching the specified point. The first time is 64 steps, in daylight. The additional check at step 176, in the dark, was motivated by the timing of fatalities in the 192-game test. These are real, freshly keyed continuations with GPU Mamba and the same frozen decision weights. The comparison is paired *within* each panel. The two groups also differ in available rewards and game progress. Lighting is not isolated.

| Start and controller | Baseline reward | Prospective | Change, 95% interval | Deaths without → with |
|---|---:|---:|---:|---:|
| Day, address, 928 games | 0.7351 | 0.7825 | **+0.0474 [0.0164, 0.0803]** | 50 → 48 |
| Day, projected whole view | 0.7690 | 0.7656 | −0.0034 [−0.0360, +0.0294] | 52 → 47 |
| Night, address, 640 games | 0.1195 | 0.1105 | −0.0090 [−0.0414, +0.0245] | 117 → 103 |
| Night, projected whole view | 0.1466 | 0.1269 | −0.0197 [−0.0558, +0.0176] | 109 → 108 |

The daylight improvement of the address method includes +0.0162 over the first five and +0.0312 over the remaining steps. Average realized moves increased by 1.21 and the number of large positive rewards by 0.040. A stronger baseline matters. Against the projected visible controller the address method's daylight advantage is only +0.0135 [−0.0174, +0.0461]. The whole-view method's initial five-step advantage at this time was +0.0094 [−0.0015, +0.0208] and it gave back 0.0128 on the remaining steps.

At night the address method gained 0.0079 on the first five and lost 0.0168 later. There were 15 deaths unique to it, versus 29 unique to visible, a −2.19 point difference [−4.22, −0.16]. This points opposite to the initial hazard concern. It is a secondary analysis on one tape and overlapping games. Neither a general survival benefit nor a general hazard is established. The projected whole-view scorer moved 1.23 fewer times than its own reference at night, with no demonstrated reward benefit. [Day](early.json) · [Night](night.json) · [Decomposition](followthrough.json)

![Reward gains and intervals over the short and repeated tests](choice.png)

## Decision for AW1 and AL1

There is a real short-horizon benefit over seeing the full route. The most direct proof is the intervention on the *same* scorer with the same memory and only the proposed destination values exchanged. The larger daylight study is encouraging for a policy trained to score consequences. The gain is not consistent over longer horizons and comparators.

- Keep the standard AW1 actor's sensory and corrected-belief access. These results do not justify giving it a fixed contact slot, eight scripted macros or a preference for movement itself.
- For the next experimental arm, use a proposal from the actor to drive a **read-only prospective query** on the four stores. Let the outcome predictor learn where to attend on the projected field. Retain a direct path from the current observation, and compare against a policy that gets exactly the same projected visual evidence. The whole-view result shows the short-horizon effect can survive removal of the privileged contact layout. Its repeated-choice result rules out declaring this design canonical yet.
- The branch-trained study uses actual alternate outcomes that are unavailable during passive watching. The separate recorded-play test gives evidence for an auxiliary predictor trained on experience. A full agent still must learn how to propose actions, when to query, how to value consequences in a longer task, and how to replan after new evidence. In AL1, insist on a real, on-policy comparison with the same observation and compute budgets. The current tests do not compare the cost of memory access against more planning or real replay.
