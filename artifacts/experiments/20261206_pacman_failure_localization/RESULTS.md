# Localize the uncovered Pac-Man failures

This experiment freezes the existing Pac-Man v2 checkpoint and its fitted reader. The v4 training store is read-only. The new overnight experiment and display qualification belong to Claude. The display-loader change, previous reader-fitter edits and experimental launch scaffolding from the earlier audit have been removed.

## Death-to-READY timing

The model receives and uses a timing signal. At 32 real nonterminal restarts, two draws per restart, the same factual reader marked all 32 true transition frames as READY. A ridge ranking probe trained on other episodes ranked the late context above the context eight observations earlier in 32/32 for Mamba belief, the spatial record and the cache tail. The previous periphery alone was 16/32. This rank is a measure of information accessible in a readout, rather than evidence of causal use.

The reciprocal swaps hold the current command and the sampling noise fixed. They change only one conditioning input between two points of the same dying trajectory.

| Conditioning | Mean READY readout probability | Draws above 0.5 |
|---|---:|---:|
| Real context eight observations early | 0.155 | 10/64 |
| Real context at the transition | 0.483 | 31/64 |
| Early context with late Mamba belief | 0.452 | 29/64 |
| Early context with late spatial record | 0.171 | 11/64 |
| Early context with late attention cache | 0.186 | 12/64 |
| Late context with early Mamba belief | 0.171 | 11/64 |

The belief swap changes the early prediction by +0.296 [+0.187,+0.407], and reversing the swap changes the late prediction by −0.312 [−0.437,−0.203], with paired bootstrap intervals over restarts. Early and late last RGB observations differ in only 0.061% of channels at the median. These are real states from the same episodes, with hybrid conditioning outside the usual joint state distribution. The reciprocal effect supports a causal role for Mamba belief, even though the other two state tensors also carry elapsed-history information.

The effect survives matching the most recent three historical commands. In the eight qualifying pairs, swapping in the late belief increases the early READY probability by +0.185 [+0.060,+0.368]. The reciprocal swap changes the late probability by −0.250 [−0.499,−0.062]. The full controlled effect is larger, and the small subset makes its magnitude imprecise.

At the exact transition the model remains underconfident, even with 96 factual observations. Keeping only the final 16 observations makes it 0.472 instead of 0.483, paired difference −0.011 [−0.109,+0.084]. Keeping 32 gives 0.594, +0.111 [+0.001,+0.220]. On a separate paired draw over 16 of these starts, clipping to 16 observations **eight observations before** the real restart raises the mean READY readout from 0.374 to 0.624, +0.250 [+0.063,+0.499]. With the 96-frame history, the same screen gives 0.687 at the transition and 0.998 one step after a real READY frame enters the history. The large jump after a real READY observation and the higher early false alarms after truncation localize a timing-specific transition error. Short clips can preserve appearance and still obscure the boundary. The intervention is on the frozen v2 world, so its transfer to v4 training is unmeasured.

[Clock information and reciprocal interventions](run/frozen_probes.json) · [Matched history truncation](run/clock_history.json) · [Historical command control](run/clock_matched_actions.json) · [Transition curve](run/ready_curve.json).

## Game over and visible death

The terminal failure can be localized by holding the real history and reward fixed and changing only the last percept supplied to the continuation head. On 24 real terminal boundaries, the generated phase is read as game over on 4/24, versus 24/24 for factual observations. The mean termination probability is 0.998 on factual frames and 0.144 on generated frames. Four observations earlier, in the corresponding 24 still-dying states, probabilities are 0.0013 and 0.130. The true-frame observations give 24/24 positive calls at the boundary and 0/24 early at a 0.5 threshold. The generated observations give 3/24 at either time. Sampling the reward in the usual way produces the same numbers here. The continuation head separates the true boundary from the still-dying frames when the generated percept is replaced with the real one.

The status reader has a low factual ceiling soon after the initial collision. It reads 7/24 factual observations and 4/24 generated observations as dying five frames after the engine changes state. At the later pre-terminal observation, it reads dying on 24/24 factual and 22/24 generated frames. This leaves initial visible death underdetermined by the readout and identifies a separate error at termination.

[Factual versus generated terminal input](run/events_visible.json).

## Frightened-ghost transitions

Selection uses the actual v2 RGB files rather than a historical detector cache that failed episode-offset verification. Targets had four observations of stable previous and subsequent blue visibility, during active play. On the first visibly blue observation near an energizer, the factual reader sees frightened ghosts in 24/24 and the one-step prediction in 15/24. On the first observation of a visibly non-blue interval, it sees blue on 0/11 factual observations and 9/11 predictions. The model predicts no blue on 24/24 ordinary factual play controls without a recent energizer. This result localizes substantial retention of the previous visible mode on natural transitions in both directions. The offset group is small and reflects sprite visibility rather than the engine's exact hidden fright-mode expiry time. It differs from false frightened appearances accumulating over long self-fed rollouts.

V4's exact emitted fright-onset count rises from 51,853 to 52,218 and fright ends from 51,752 to 55,599. This supplies modest event exposure changes, with greater lineage diversity. No trained v4 checkpoint was used in this comparison.

[Factual-context blue-appearance screen](run/frightened.json).

## The training mix and remaining visual behavior

| Same 12,802,048-observation budget | v2 | v4 |
|---|---:|---:|
| Emitted READY transitions after death | 27,813 | 28,050 |
| Emitted READY transitions with the death onset still inside the same input episode | 27,813 | 20,123 |
| Physical READY transitions with the death onset present | 2,312 | 3,141 |
| Terminal game-over transitions | 13,573 | 13,683 |

In both corpora every complete restart clock lasts 40 or 41 observations. V4 adds 829 physical complete-clock examples and more independent trajectories. Repetition in the fixed training schedule falls enough to reduce intact clock exposures by 27.6%. Most of the shortened v4 restarts were intentionally collected as onset clips. This narrows the plausible data benefit to greater variety and coverage of the transition pixels. It supplies no time-series evidence that a v4 model will learn a sharper transition.

The raw-image ghost census uses 192 active windows per corpus. Both average 2.8 visible named ghosts, and a visible ghost remains visible at the next observation on 98.8% of v2 sightings and 98.6% of v4 sightings. Real appearance transitions are 0.062 and 0.070 per frame. The measured ghost-persistence exposure is similar. From factual v2 history, native sampling at K=1, K=4 and K=8 gives the same 49/64 ghost centers within 8 pixels. Supplying half target signal raises that to 51/64. The decoder finds all 64 centers in the factual tokens. Among the 56 ghosts visible in both consecutive real frames, carrying forward the previous position is within 8 pixels on 53/56. The four-step world is within 8 on 47/56 and drops six of those ghosts, each visible in the factual history. Prior factual-feedback tests show first-step ghost errors with real history and stronger sustained omissions when self-fed. The present sweep finds no gain from a larger sampling step count on this cohort.

On 32 recorded continuous same-key motions with ordinary forward movement on both sides of the target, v2 reaches the real displacement at the median. Ground-truth tokens read out at 0.987× and predicted tokens at 1.002×. The sampled mean counting missing predictions as zero is 0.724×, with 6/32 unreadable or below half progress versus 1/32 for factual input. The archived sealed junction comparison shows a stronger initial-lag signature there, with steps two and three close to real speed. This supports looking at the distribution of decision-frame outcomes. V4 directly raises matched decision histories and physical release coverage, so it targets that exposure gap. The trained effect remains open.

[Raw coverage and exact emitted counts](run/coverage.json) · [Ghost sampler and continuous-steering probes](run/frozen_probes.json) · [Previously measured junction timing](../20261206_demo_failure_audit/run/straight_horizons.json).
