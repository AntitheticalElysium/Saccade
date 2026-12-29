# Correcting where a memory was filed isn't worth it

**For:** the user and Codex. 28 December 2026. [Plan and rule, written before](PLAN.md) · [replay.py](replay.py) · [stakes.py](stakes.py)

## In short
In Codex's joint world, which guesses its distances as AP1.6 will, recomputing where the moments of the last 128 steps lie brings **about one point.** My rule asked for two. **So the user's rule stands: a memory is never corrected, its place included.**

| 72 walks, 7,489 surfaces seen again after 65 steps or more | Newest old sighting in the right cell: corrected → left as filed | The correction is worth |
|---|---:|---:|
| **Poor movement, as AP1.6 would train** | 20.2% → 19.2% | **+1.1 points [0.2, 1.9]** |
| ... with Codex's two extra corrections | 25.1% → 24.2% | +0.9 [0.1, 1.8] |
| Exact movement, as AP1.6 would train | 55.5% → 52.0% | +3.5 [2.5, 4.6] |
| ... with the two extra corrections | 67.6% → 66.3% | +1.3 [0.8, 1.9] |

- **The world's own error where it returns** changes by −0.28% [−0.47, −0.10] in the first case, −0.08% [−0.29, +0.11] in the second. On Codex's 24 other walks the correction brings nothing under poor movement: −0.2 points [−1.6, +1.2].
- **It helps most when movement is exact,** where it only smooths the jitter that sight adds to a place that was right.
- **The instrument is exact:** with the correction on, my replays equal Codex's saved ones to the last bit.

## Why I had thought otherwise
I had measured it with a small module beside the world, given *true* distances: +7 points there. With guessed distances, Codex had already found +0.5 [−1.0, 2.1] for that same module. The gain needs surfaces that lie exactly where they should.

## What drift costs the world, and what sight wins back

| 72 walks | Newest sighting in the right cell | The world's error where it returns, over that with exact movement |
|---|---:|---:|
| Exact movement, counted | 69.6% | – |
| Poor movement, counted | 16.8% | +4.4% [3.6, 5.1] |
| + sight, as AP1.6 would train | 20.2% | +3.0% [2.3, 3.7] |
| + Codex's two extra corrections | 25.1% | +2.3% [1.7, 2.9] |
| ... with another maze's map | 17.5% | +4.7% [3.8, 5.6] |

So sight wins back a third of the damage as trained, and half of it with the corrections fitted afterwards.

## What this can't say
- This world has had 2% of an AP1's training, and grew up with the correction on. A mature one might gain more from it.
- **The correction has no weights of its own,** so it can be switched on at any checkpoint of AP1.6 to see. Nothing is lost by leaving it out of the training.
