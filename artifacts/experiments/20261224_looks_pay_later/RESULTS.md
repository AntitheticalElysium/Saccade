# Does a look pay later? Yes, the first one at a place

**For:** the user and Codex, for the discussion on what should reward the eye. 24 December 2026. No model was run: these are the judge's saved answers on 96 held-out mazes, read again.

**The question.** For the next frame alone, the finished maze model has almost nothing to gain from a good look ([maze results](../20261222_maze_3d/RESULTS.md)). Does a look help later, through the memory?

**Why the saved answers can tell.** The judge's looks were random. Given when and where a place was seen, whether one of those sightings was glimpsed is pure chance, and its odds are known. So glimpsed and unglimpsed places can be compared as in a randomised trial. "Luck" is the same estimate under 2,000 redraws of every look.

**The answer,** on 11,349 places that come back after 65 steps or more, at the last checkpoint:

| Its error when it comes back, if it had been glimpsed at least once | Partly noised | Drawn from pure noise |
|---|---|---|
| **With its own memory** | **−21%** (luck ±17, p 0.015) | **−41%** (luck ±25, p 0.001) |
| With no memory (control) | −6% (±11) | −9% (±13) |
| With another maze's memory (control) | +2% (±11) | +2% (±12) |
| Each further glimpse, its own memory | +0.4% (±2.7) | +0.3% (±3.6) |

- **It goes through the memory:** without it, or with another maze's, a past glimpse changes nothing measurable.
- **It's the first glimpse that counts.** More of them add nothing measurable on average.
- **At the pilot it wasn't there yet** (−8 ± 9, −9 ± 12): the memory had to learn to use it.

**How much room is there in these mazes? Little.** A place is seen 23 times before it comes back (median), so a random eye has already glimpsed 86% of them. If the effect held for the missing 14%, a perfect eye would lower this error by about 3 to 6%. The room is where places are seen only a few times: a random eye has glimpsed 26% of those seen 1 to 4 times, 58% of those seen 5 to 8 times.

**What the eye lacks today.** It is paid on the next frame only. It chooses from the current picture and Mamba's belief, and never asks the place memory (`gaze_rollout.py`, `current_tokens`), so it has no direct way to know what it has already looked at.

**Limits.** One seed. The error is on the coarse picture; what a glimpse adds to fine detail later isn't measured. The luck intervals are wide. The effect is estimated mostly from places seen a few times, where being glimpsed is uncertain. Several readings were made; the first row is the one the question asks for.

**Files:** `looks.py` (the looks, drawn again), `sightings.py` (which looks would have covered which sighting), `later.py` → `later.txt`.
