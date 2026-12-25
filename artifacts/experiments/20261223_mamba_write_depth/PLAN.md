# What should Mamba write, from which layer, and what teaches it?

**For:** the user and Codex. Written before the code, 23 December. AP1.5's last checkpoint, frozen; small readers and one gradient reading. No world is trained and nothing canonical changes.

**Where we stand.** Mamba reads its memory just before its fourth layer and writes from the same level: the state after three layers. That was chosen so that a whole sequence can be processed at once, and never tested against the state after six. Codex's `20261223_world_identity` compared the state *after a result* at layer 3 with the
*prediction* at layer 6: the second said far more about a world's rules (recovery R² 0.94 against 0.72). Two things differ there, the depth and the kind of token.

## 1. Depth (the user's question)

| Claim | What else could explain it | The control |
|---|---|---|
| Deeper states are better things to store | Predictions, not depth: a prediction averages out noise | The same token at every depth, and both tokens at both depths |
| | Deeper states are only easier to read, and a trained writer makes up for it | Every source with a writer trained on the same task |

Same worlds, targets and forecast head as Codex's writer test (`20261223_replay_credit/training.py`): 576 worlds to fit, 72 to monitor, 144 to test; the past up to five steps before each block of 64 rewards, pooled; next-reward loss. Sources: the percept after the result, and the command, after three layers and after six. Writers, from the same fresh start for every
source: **plain** (the normalised state is averaged and the reader learns; see 2), **trained** (the softmax writer, credited over the whole past), **recent** (credited over the last 64 writes), **random** (never trained).

**Decides:** if six beats three with the same token and a trained writer, layer 3 isn't good enough and a deeper write is worth designing. If the trained writers tie, it is good enough. Beside it, what each source says of the eight rules after 1,260 steps, by ridge regression.

## 2. Is replay needed at all?

A writer needs far credit only because it is *non-linear before the sum*. If the store kept the normalised state itself, the sum of `key ⊗ state` could be projected **when it is read**, and every past write would be credited exactly, for free: no replay, no cache. **Plain** above is that memory. If it does as well as the trained writer, at some depth, replay is unnecessary. If it does worse, the
non-linearity earns its place, and what far credit adds must be weighed against its machinery.

## 3. Why didn't AP1.5's own training teach the writer?

In Codex's test, crediting only the last 64 writes already gives 70% of the gain. AP1.5 had that reach for 25.6 M frames and didn't get there. **Claim:** another loss drives this writer. **Alternative:** the signal is there and only its reach is short. **Reading:** on AP1.5's own training streams, the gradient each loss group sends to the association's four parts, its size and its
direction, at three checkpoints. If the picture's loss dominates and disagrees with the forecasts', longer reach alone would not fix it.

## 4. Checks on Codex's numbers

The main contrasts recomputed from his saved predictions, and the writer's rank from the checkpoint.

## Added after the first reading

- **The memory's echo.** In AP1.5 the states after layers 4 to 6 already contain what Mamba read, so "deeper is better" could be the memory hearing itself. Control: the same states with the read switched off (`extract.py quiet`). Layer 3 comes before the read and doesn't change.
- **What "AP1.5's own writer" can show.** Every fit starts from AP1.5's own forecast, which already contains what its memory gave. "Own" therefore says what its writes would *add*, not what they are worth. The forecast with the read off gives the second number.
- **Age (`dilution.py`).** The read is an average over all past writes and only the current chunk is credited, so the lesson should shrink as chunk / past.
