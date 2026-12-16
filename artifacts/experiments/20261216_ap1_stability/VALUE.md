# Does a better picture produce a better decision?

## Matched plans

On 192 distinct DEV games, branch after 96 real observations. On each root the first plan is the recorded action tape. The other substitutes INTERACT when the recorded first action was movement, otherwise a seeded direction. The following 14 commands are identical. Replay both in the simulator with the same 64 fresh random tapes per root (24,576 continuations). I also checked the recorded tape with its original keys against every saved position, reward, terminal label, health and visible creature location. The model receives no future game state. Within each model draw the two plans and two memory conditions use common random numbers. Only the first command is known at the outset.

The choice score is **mean simulator reward forgone** relative to selecting the better of the two plans. I use expected one-step rewards summed until the sampled terminal step, discount .997, and no learned terminal value. At ties the predicted plans receive equal probability. The paired CPU study uses two draws, then a separate eight-draw GPU replication uses new latent noise and samples, native Mamba, and BF16 autocasting. They are not 10 independent databases or world seeds. The game panel is the same.

| Horizon | Roots with a real difference | CPU intact / prior | GPU intact / prior | GPU difference [95%] |
|---|---:|---:|---:|---:|
| 1 | 30 | .0002 / .0002 | .0002 / .0002 | 0 |
| 4 | 59 | .0047 / .0052 | .0061 / .0063 | −.0002 [−.0015,+.0008] |
| 8 | 97 | .0140 / .0161 | .0178 / .0168 | +.0010 [+.00002,+.00236] |
| 15 | 131 | .0497 / .0412 | .0306 / .0320 | −.0014 [−.0067,+.0027] |

All 192 roots enter average regret, including ties. At 15 the eight-draw preferences changed 39 times when access to place reads was removed. On 20 changes the simulator payoffs differed meaningfully (>1e−6). Ten helped and ten hurt. At eight steps the small difference changes sign across the two studies. Memory improved navigation in the targeted four-step [return study](../20261216_ap1_integration/RESULTS.md). This wider study provides no consistent gain in plan ranking. Absolute 15-step return errors were .2815 / .2784 with the larger ensemble. The planned primary question, incremental place memory benefit at 15, remains unresolved.

### Does imagination itself help?

Yes on this limited choice task. At 15 steps the eight-draw intact regret of .0306 compares with .0633 random [paired change −.0558, −.0109] and .0522 using only expected reward on the first step [−.0429, −.0036]. Simply keeping the original plan cost .0230 [difference −.0100,+.0295]. The original actions were chosen under real play. They are an informative reference and supply a favorable suffix. An open-loop branch cannot adjust its next action when the imagined scene changes. This evaluates the information in a world model, not an actor.

- Cost for one, two, four and eight draws per plan, averaging within the same GPU sample bank, was .0428, .0386, .0348 and .0306. The additional computation does not remove systematic bias.
- The existing multi-step reward forecasts cost .0218 at four steps and .0412 at eight, against .0061 and .0178 by simulating the planned commands. Those auxiliary heads only see the first command and have to average over later actions. They are a useful performance reference but cannot score a supplied action sequence directly.
- Keeping the scoring horizon at 15 and using only the first 1, 4, 8 or 15 dreamed rewards to choose gave .0522, .0330, .0315 and .0306 in the eight-draw run. The two-draw study gave .0522, .0267, .0279 and .0497. There is no robustly selected cutoff here. A bootstrap from real experience would be a different estimator.

[Two draws](plans.json) · [Eight draws](multi_plans.json) · [Hold target fixed](multi_horizons.json)

## Why are the returns optimistic?

The real mean across both plans was .129. Dreamed expectations were .305 on CPU and .326 on GPU. Summing actual sampled rewards instead of their predicted means gave .302 and .325. The discrepancy persists in both the estimated distribution and realized model draws.

| Eight draws, intact | Model | Simulator |
|---|---:|---:|
| Large rewards (≥ .5) per path | .381 | .222 |
| Negative events per path | .393 | .554 |
| Death by 15 | 3.81% | 6.75% |

Of the .1955 excess in discounted **sampled** return, .1560 came from large positive events, .0435 from too little negative reward and −.0040 from small gains. Missing threats could contribute to insufficient negative reward. They cannot account for the dominant positive excess on their own. I verified that in the simulator reward equals change in achievements plus 0.1 times health change. A large predicted reward is still a proxy, especially on simultaneous damage.

### Two confounds

1. The recorded commands earned .270 on their original futures, compared with .169 on new stochastic continuations. Across games, difference +.101 [.062,.142]. Those commands were chosen on the recorded trajectory. Playing the same commands from a different stochastic state is a harder problem. Both the imagined and simulator counterfactuals honor the same commands.
2. Beginning a branch with a fresh Mamba state after ignoring the earlier part of a life creates artificial novelty. Replaying **real observations** after that cut still led to .386 of forecast reward against .270 recorded. Carrying Mamba alone from real episode start reduced that to .258. The specific prior-reward intervention and replication are documented in [the memory study](MEMORY.md). The initial evaluation used truncated real history. Its absolute optimism should not be assigned wholesale to the trained continuing system.

At the very first command, counterfactual reward is sometimes overestimated even with full lifetime history. When a recorded move becomes INTERACT, full-history expected payoff was .0648 vs .0240 in 101 true forks, difference +.0408 [.0121,.0759]. In a separate analysis of the older 256-state panel the 204 cases where the actual action was not INTERACT gave .0492 vs .0094 for hypothetical interaction, excess +.0398 [.0208,.0597]. Actual interactions on that reward-enriched panel were underpredicted. The interaction discrepancy persists in its unenriched half. This is an action-specific calibration risk and a reason to guard against exploitation in a future policy.

[Reward decomposition](multi_returns.json) · [History and sampled feedback controls](grounding.json) · [Action-conditioned comparison](support.json)

## The earlier Mamba state in autonomous dreams

Repeat the first **two** GPU tapes, preserving all random numbers and the 96-step prehistory, with one intervention. Load the Mamba carry after the omitted earlier real frames, computed from episode start with actual S1 looks. Keep the incoming prediction at the cut null on both sides. Start the record, recent attention and place bank at the original cut, then rebuild them over the same 96 observations. This isolates information supplied through Mamba. It allows later stores and predictions to respond to it. It is a partial burn-in and therefore still differs from a run carrying all AP1 state from episode reset. The four roots with zero omitted frames reproduced all 15 draws of positions, rewards, means and terminations bit for bit.

| Horizon | Absolute error, reset | Absolute error, carry | Mean bias, reset | Mean bias, carry |
|---|---:|---:|---:|---:|
| 1 | .0318 | .0208 | +.0239 | +.0126 |
| 4 | .0868 | .0510 | +.0493 | +.0115 |
| 8 | .1533 | .0901 | +.0948 | +.0252 |
| 15 | .2952 | .1930 | +.1992 | +.0720 |

At 15 the MAE improvement is .1022 [.0616, .1452]. Error in the difference between plans fell from .1929 to .1609. Actual reward forgone remained unresolved, .0389 versus .0404 [change −.0174, +.0212]. With the earlier carry, intact retrieval cost .0404 vs .0428 with prior-only reads [−.0193, +.0120]. A better return estimate can move both alternatives together.

The improvement is concentrated in large positive events. Their mean discounted sampled contribution fell from .3866 to .2390 against .2148 in the simulator. The remaining gap in those events includes zero [−.0078, +.0589]. Negative reward still contributed only −.0651 against −.1198 [gap +.0355 to +.0755]. The fraction of paths ending in death fell further from 3.91% to 2.73% versus 6.75% in the actual game [carry minus simulator −6.31 to −1.88 points]. These are the paired two-draw figures. The returns from sampled reward sequences differ slightly from sums of the forecast means.

**Practical implication.** Burn in the belief from real life or branch from a coherent snapshot as the design specifies. Otherwise the test partly measures an artificial loss of remembered achievements. The danger deficit is a distinct research target. Check it explicitly on the actual acting distribution before reinforcing dream returns.

[Matched earlier-state replay](older.json) · [Distant action selectivity](MEMORY.md)
