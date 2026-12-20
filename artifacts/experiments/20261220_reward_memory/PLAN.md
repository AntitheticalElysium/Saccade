# Does Mamba's reward and continuation forecast leave a gap that episodic memory could fill?

20 Dec 2026. The user: return to what Mamba contributes to AP1, its reward and continuation forecasts, and establish whether episodic memory can complement those responsibilities, without changing the world's dynamics. Measurement only: AP1 world 1 frozen, no training.

## The demand Classic already contains

Classic pays an achievement once per life: reward = new achievements + 0.1 x health change (craftax_classic/game_logic.py). Predicting the reward of a repeat opportunity, such as a second drink, a second cow or a second wake-up, means remembering whether it already paid in this life. Codex showed that Mamba carries part of this (20261217_memory_in_action, MECHANISMS.md). Withholding the matching earlier +1 from the belief's input raised the predicted chance of a large reward at a repeat from 4.5% to 18.2%. That measures sensitivity to an edit, not the error left on intact histories.

## Data and model

- **Games:** AP1's 1,009 held-out DEV games (artifacts/eda/s0, 304,898 transitions, 1,004 deaths), played by the corpus players. AP1 never trained on them.
- **Model:** AP1 world 1 (`ckpt_10.pt`) on its native GPU recurrence, with the S1 gaze tape. Perception, S4D record and Mamba run over each whole game, exactly as in Codex's binding replay (binding.py `replay`) but with untouched histories.
- **Reading:** at every action token, the forecast-mode reward distribution and the continuation forecast. This is the trained `reward_forecast_1` / `cont_forecast` pair, from the belief before the next frame.
- **Labels:** Codex's ledger (`20261217_memory_in_action/run/ledger.npz`, checked against every recorded reward, termination, position and achievement): which achievements each transition would fire if none had paid before.

## Classes

Each transition gets one class:

- **first payment:** some achievement fires for the first time in this life;
- **repeat:** an achievement that already paid in this life would fire again, so the true reward lacks the +1. Its age is the number of steps since that achievement paid.
- **other reward:** nonzero reward from health alone;
- **quiet:** everything else.

## Readings

1. **Size:** each class's share of the reward-forecast loss (the trained negative log-likelihood), summed over all held-out transitions.
2. **The memory question:** the predicted probability of a large reward (at least 0.5) at repeats, by age (1-16, 17-64, 65-256, > 256 steps), with whole-game bootstrap intervals. Also the same probability at first payments.
3. **Competing explanations for an age trend, with their controls:**
   - Event types differ with age (Codex's caveat): every reading is also given by achievement type.
   - Later in a game everything is harder: repeats by age within bands of game time, and first payments by game time.
4. **Continuation, as context:** the continuation loss's share on the 1,004 death transitions, and the predicted survival probability there.

## What each outcome rules out

- **Small share and flat in age:** rules out a reward gap that memory could fill in Classic. Mamba covers its own memory needs here, and Phase 3's null had no gap to fill.
- **A rising age trend that survives the type and game-time controls, with a material share of the loss:** rules out "Mamba already holds what reward needs", and identifies the gap and its size. That gap is the natural judge for an episodic read in Mamba.
- **A rise explained by type or game time:** rules out forgetting as the cause.

No verdict on architecture; readings are reported for a joint decision.

## Follow-up (user, same day): any situation where Mamba could use memory, and what if Mamba were cut off?

**Game audit** (craftax_classic source). The hidden state that outlives the current frame:

- achievements: reset at death; measured above;
- the four accumulators: clocks, set aside by the user;
- mob health and attack cooldowns: zombie 5 steps, skeleton 4;
- mobs out of view: zombies chase within 10 cells and despawn beyond 14;
- plant ripening: 600 steps after planting;
- out-of-view terrain: the spatial store;
- the random key.

**Threats, sized on the held-out games** (`threats()`): damage events and deaths by cause, sleep and night, and whether the attacker had been out of view in the 8 steps before it attacked.

**Mamba with a limited span** (`run --reset 64`, `span()`). Same frozen AP1 and games, with Mamba's recurrent state reset to its initial state every 64 steps, the length of its training chunk. The S4D record, percepts and reward inputs are untouched. This is the user's "cut Mamba off", measured on the frozen model before anything is trained.

- **Claim:** what the reward forecast knows about payments older than the last reset lives only in Mamba's state.
- **Competing explanation:** a mid-game cold start degrades everything, whatever the age of the evidence.
- **Separating control:** at equal time since the reset, compare repeats whose earlier payment came before the reset with repeats whose payment came after it. Both carry the same cold start.

**Readings:**

- P(large) at those two kinds of repeat, by time since the reset;
- first payments under the reset;
- the total change in reward and continuation loss.

**What each outcome rules out:**

- **Payments before the reset forgotten, payments after it kept:** rules out "the record or percepts carry it". A span-limited Mamba would hand a read a natural job in an unchanged game: thousands of held-out repeats per evaluation.
- **No difference between the two kinds:** rules out Mamba's long state as the carrier. A span limit would then create no demand for a read here.
