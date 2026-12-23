# Whose errors, and what when the context changes?

**For:** the user and Codex. 23 December, night, written before the fits. It answers [Codex's review](../20261223_context_review/RESULTS.md) of [my study](../20261223_memory_read/RESULTS.md).

**What Codex claims.** Saccade's own reward forecast (G4) can supply the errors. No extra predictor is needed. It beat mine by 1.16 [0.54, 1.78], and updating the memory every 64 actions during training keeps 97% of that. On ordinary games there was a small possible cost.

## 1. Whose errors? (`own.py errors`)

His test ran on the CPU: 0.4 M actions from persistent worlds only, and my predictor against a head trained for 25.6 M frames. Three things could change the answer at the real scale:

| Doubt | Test |
|---|---|
| My predictor had too little training | Same rig as `real.py`: 5.1 M actions of the run's own stream, three fits each |
| The cost on ordinary games came from never training on them | The stream holds both, half and half |
| It depends on his CPU code | Mine is separate: AP1.5's kernels, my own sums and gradients |

**Arms:** nothing to read; my extra predictor; the agent's own forecast, updated every 64 steps in training and at every step when judged, as in life. **Judged** on the 144 DEV worlds (late next reward) and the 397 ordinary games.

**Rule:** if the own forecast is at least as good and costs no more on ordinary games, the extra predictor goes. If mine is clearly better at this scale, its cost is worth discussing.

## 2. When the context changes without notice (`own.py change`)

Both of us sum over a whole world and are told when a new one begins. A rover is told nothing. Codex showed that two rival forecasts can sort it out *when the possible boundary is given*.

**Idea, from motor learning.** Fatigue is a fast disturbance, damage a slow one, and the learner must find which timescale an error belongs to ([Körding, Tenenbaum & Shadmehr 2007](https://doi.org/10.1038/nn1901)); a fast and a slow process together explain human adaptation ([Smith et al. 2006](https://doi.org/10.1371/journal.pbio.0040179)); cortical neurons hold reward memories over a wide range of time constants ([Bernacchia et al. 2011](https://doi.org/10.1038/nn.2752)). So: **keep the same errors summed over several spans at once, and let the reader learn which to trust.** No detector, no threshold, no boundary.

| Claim | What else could explain it | Control |
|---|---|---|
| Several spans handle an unannounced change | Training with unannounced changes is enough | One sum, trained with the same unannounced changes |
| | Any memory hurts after a change | Nothing to read; and the change announced (the memory emptied) as the ideal |
| They cost nothing when nothing changes | — | The same worlds, late, with no change before them |

**Change:** in training, half of all new worlds begin without notice: the memory simply goes on. Judged on DEV by letting each world follow another, in silence or announced. The errors come from the same source in every arm (the agent's own forecast without the read, the best of part 1), so that only the summing differs. Spans: the whole past, then 1,024, 256 and 64 steps. Three fits each.

**Decides:** several spans are worth having if, after a silent change, they lose clearly less than one sum trained the same way, and are not worse late in an unchanged world. If one sum trained with silent changes does as well, the reader can cope alone and spans are not needed.

## Added after the first fit of the own forecast

It ran away: the training loss improved for some 280 updates, then rose far above the empty reader's. The mechanics are sound (sums exact, gradients through the blocks agree at a cosine of 0.994, an extra predictor learns normally in the same code). **Suspect: the loop.** The memory corrects the forecast, so the error shrinks, so the memory fades, so the error returns; with a delay of 64 steps and a reader that grows stronger, such a loop can overshoot.

| If the cause is | Then this is stable | |
|---|---|---|
| the delay | "own, exact": the same, updated every step in training too | one fit, slow |
| the loop | "own, unread": the agent's own upper layers and head, run a second time without the new read. No new weights, no order of computation imposed | three fits |

My first fits also held one outlier row at the very start of the run (a command that was never seen); fixed.
