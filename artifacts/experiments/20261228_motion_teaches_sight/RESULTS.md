# Can the agent's own movement teach its sight where it is?

**For:** the user and Codex. 28 December 2026. [The plan, with its marks](PLAN.md) · [the design it serves](../../../saccade/design/PLACE.md) · [Codex's side of the question](../20261228_sensed_place/RESULTS.md): learning distance and movement from pictures.
A small module alone, no world model: 480 training mazes, the looks as the maze agent's eye codes them, the true distance of what is seen, and a sense of movement that drifts. One training of each kind.

## In short
1. **Yes, movement teaches sight, if it was recorded well.** Taught by exactly recorded movement, then sent on 1,000 steps with a poor sense of it, the agent stays 0.55 m off instead of 1.69 m, and no longer drifts away. With exact movement it leaves a right place alone (3 cm). Taught by a poor robot's recordings, it learns next to nothing.
2. **Its sight isn't what limits it, its map is.** With memories filed where it truly was, it stays within 0.21 m. Its own were filed while it was drifting, and stay there. If memories are final at once, even a perfect recogniser does no better than this.
3. **Memories that settle first make a better map.** With what a stretch's end revealed carried back over the last 128 steps, which costs nothing, old memories within 25 cm go from 40% to 49% in small mazes and from 17% to 23% in large ones; to 54% and 28% if those steps also ask once more. Nothing was retrained. Repairing older ones adds nothing.

## The marks

| | Mark | Result | |
|---|---|---|---|
| **1. Keeps its place** (poor robot, old memories within 25 cm of where it looks for them) | 65% passes, 40% fails | 44% [40, 49]; never asking 7% | **in between** |
| **2. Leaves a right place alone** (movement exact) | at most 5 cm off | 3 cm [3, 4] | **passes** |
| **3. Recognises** | 15 points better than without old memories | +35 [32, 39] | **passes** |
| | ... and than with looks that belong to other surfaces | +12 [9, 14] | **in between** |
| **4. A teacher that drifts itself will do** | keeps four fifths of the gain, or loses half | 10% [8, 12] within 25 cm, where the exact teacher had 42% at the same age (1,000 updates): nine tenths of the gain are lost | **fails** |
| **4b. ... with a better lesson:** lost on purpose, and back to where it believed itself to be | 37% passes, 26% fails | 16% [14, 18]; and 24 cm off when movement is exact | **fails** |
| **5. Living the past again corrects the map** (fresh mazes) | 10 points more, small and large | +10.6 [7.6, 13.4] and +11.2 [7.6, 14.9] | **passes** |
| **6. ... all of it,** not just the last steps | 5 points better than repairing the last 128 steps | −3.6 [−5.9, −1.5] and +0.2 [−2.6, +2.9] | **fails** |
| **7. ... and spoils nothing** (movement exact) | at most 5 cm off | 5.5 cm [4.0, 7.1] small, 5.6 [4.7, 6.6] large | **in between** |

**The first mark was mine, and too high.** I set 65% without asking what the rule allows. [ceiling.py](ceiling.py): on the same walks, a recogniser that never errs gets 36% if it only corrects the present, 47% if it also bends its last stretch, and 73% only if every position is fitted again.

**Mark 6 failed, and that is good news.** I expected old stretches to need repairing for as long as one lives. They don't: the gain comes from the last two stretches. So memories needn't be moved for ever, only settle for a while.

## What each part brings (24 mazes never read before; 2,048 memories and 12 surfaces a frame, as it was trained)

| Old memories within 25 cm / 50 cm | 12 small mazes | 12 large mazes |
|---|---:|---:|
| Never asks | 7 / 26% | 3 / 11% |
| Asks; files each moment at once, for good | 40 / 77% | 17 / 40% |
| + carries back what the last stretch's end revealed (closed form, free) | 47 / 83% | 20 / 44% |
| + ... over the last two stretches | 49 / 85% | 23 / 47% |
| **+ the last two stretches ask once more** | **54 / 89%** | **28 / 59%** |
| + any two old stretches ask once more, instead | 50 / 85% | 28 / 58% |

Carrying back alone brings 7.0 points [5.5, 8.6], and asking once more 5.5 [2.6, 8.3] on top. In the agent the second isn't cheap: the judge is Mamba, which would have to live those steps again. So [PLACE.md](../../../saccade/design/PLACE.md) starts with the first. How far off it is in absolute terms hardly moves (0.41 → 0.39 m, 1.00 → 0.89 m): what improves is how well the memories agree with each other, and that is what recall needs.

**The flaw:** its doubt gets too small: inside its own 68% ring 53% of the time with neither, 43% when it carries back, 32% when it also asks once more. It never trained with settling. Codex, who repeated the idea on readings of its own (the right memory in the right cell, 38% → 47%), sees the same.

## What the looks add
Two thirds of what recognition brings comes from the shape of the place, one third from how it looks. So distances matter: with distances guessed from pictures, Codex finds the same module 0.66 m off instead of 0.50.

## What a recording must hold
**Its movement has to be recorded well.** Both lessons without true positions used a *poor* robot's recordings, and both failed:
- **the count since the life began as the answer** (4): old memories and the answer disagree by metres, so whoever rightly recognises an old place is told that it is wrong;
- **lost on purpose, and back again** (4b): the answer is short, but the map it practises on is as distorted as the recording. It learned a little (7% to 16%), with coarse matches that disturb a right place.

That robot's recording is 0.53 m off after 50 steps and 0.92 m after 100: not "good over a short way". A good robot's (2% slip, 1 degree per 100 m) is 0.19 and 0.33 m off, and 0.75 m after 1,000 steps. **Whether that is good enough is not tested,** and it decides whether real recordings can teach this. The mazes' recordings are exact, so there the lesson works.

**Distances:** a module trained on true ones and given guessed ones loses most of its gain (Codex). Whether one trained on guessed distances does better is not tested here either. I had planned it on top of 4b (mark 8 in the plan); once 4b failed, it could only fail too, so it wasn't run. The means are in place (`sense=guessed`).

## What limits it, part by part (the 20 mazes of the plan, 8,192 memories, 81 surfaces)

| | Off | |
|---|---:|---|
| As designed | 0.55 m | |
| Memories filed where it truly was | **0.21 m** | its map costs most |
| 16 frames asked at once instead of 64 | 0.41 m | so does waiting: a stretch can't ask its own moments |
| Never asks | 1.69 m | |

## Mistakes on the way
- **In my first exam it believed its eyes too much.** It had learned with 12 surfaces per frame and was examined with 81, all added up. Surfaces of one view err together, so more of them don't make it surer. Corrected before any mark was read for good: exact movement went from 14 cm off (a failure) to 3 cm, the poor robot from 0.72 to 0.55 m.
- **A leak in the first version of living the past again:** it could draw a moment not yet lived, whose place was still the true one. Found before its result was read; unlived places can't be read any more.
- **Its doubt before a picture was already changed by that picture** (found by Codex). Its places weren't, and no mark hangs on it. In the agent the world must be given the doubt from before.
- **Its first training misfiled memories and left out the beginnings of lives** ("pilot-exact", kept beside: 43% within 25 cm, 0.65 m).
- **The settling idea came after the first walks,** so it was written down with marks of its own and read on fresh mazes.

## What this doesn't show
- **That Mamba can be the judge.** Here it is a recurrent network of 64 units with nothing else to learn.
- **That the world gains from it.** No picture was drawn.
- **How well movement must be recorded, and whether distances can be guessed** (above). Codex's small trainings on guessed distances gained little (2.1 to 1.6 m), with an eye that had never been trained.
- **One training of each kind,** so differences between trainings are not in the intervals, which resample mazes.

## Files
[place.py](place.py): the module, its training, the walks · [test_place.py](test_place.py): its mathematics against the definitions, seven tests · [ceiling.py](ceiling.py): the perfect recogniser. Walks and weights in `~/.cache/saccade_runs/20261228_motion_teaches_sight`.
