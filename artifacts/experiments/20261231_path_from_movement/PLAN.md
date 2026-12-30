# Can Saccade's Mamba keep a path at all, when its own movement is all there is?

**For:** the user and Codex. 31 December 2026, written before any result. Processor only: the card is Codex's tonight. A diagnosis of [AP1.7](../20261230_ap17/RESULTS.md), not a candidate for anything.

## Why

AP1.7 fails to say where it is relative to more than about 30 steps ago. Codex's explanation, being tested in `20261230_objective`: the lesson is a likelihood, so a wide uncertainty is an easy way out, and it starves the estimate itself.

Read again from its stored answers on 96 held-out mazes (`chain.py`), AP1.7 looks different. Its answers about 4 steps ago are fair, and *chained by hand* they make a path: after 256 steps 5.7 m off, once one constant heading bias is removed, against 10.6 m when it is asked directly (saying "I haven't moved" gives 10.6 m; adding up the
impaired sensor, 1.3 m). **It feels its movement and doesn't accumulate it.** Beyond 60 steps its heading is no better than chance, and without a heading no position can be right.

## The test

The same six Mamba-3 layers, the same spatial head, the same questions (14 earlier moments of its own, as AP1.7 draws them), the same impaired sensors and the same recorded walks. But no picture, no memory, no other task: the input is the sensed movement and the last command. 64-step lessons with the state carried on, as AP1.7. One pilot's
dose (2,500 updates of 16 x 64), then three times that.

| Lesson | Position | Heading |
|---|---|---|
| **AP1.7's** | likelihood | likelihood |
| **Codex's proposal** | squared error in metres; its uncertainty fitted apart | likelihood |
| **Both freed** | the same | 1 - cos of the error at a fixed weight; its certainty fitted apart |

## What each outcome would mean

| After one dose, 256 steps back | Then |
|---|---|
| AP1.7's lesson keeps a path (under 3 m) | The lesson is not what stops AP1.7: something in the whole agent is (the other tasks, a small weight, the pictures) |
| It fails and Codex's keeps one | Codex's explanation holds |
| Only *both freed* keeps one | The explanation holds, and heading must be freed as well |
| None does | The lesson isn't the culprit. What is asked of this state and this readout is too hard at this dose; three doses say whether time cures it |

**My expectation:** none keeps a path at one dose, or only *both freed* does, because position depends on heading.

**What it can't tell:** anything about recognising places. Adding up one's own movement isn't understanding space. One seed. Learning rates are kinder than AP1.7's (3e-4 for Mamba, 1e-3 for the rest), so failure here is stronger evidence than success.

---

# A positive control: the counted place as one more sense

*Added at 00:32, after the first dose of the three lessons (256 steps back: 10.3, 9.5 and 10.0 m; none keeps a path), before this result.*

**What is still open:** either Mamba can't *count* its steps at this dose, or the head can't *read* a relation out of two states even when the place is in them. **Counted:** the same learner with AP1.7's lesson, which also feels where its own impaired steps, added up, have taken it since the start (forward, left, direction). That sum is
the sensor's own, with all its drift. It is step 1 of [our design of 27 December](../../../saccade/design/PLACE.md) ("the place I believed in moves along"), which AP1.7 asked Mamba to learn instead.

| 256 steps back, one dose | Then |
|---|---|
| Under 3 m (the sensor added up: 1.3 m) | The head and the lesson work. Counting is what isn't learned |
| Still about 10 m | The readout is at fault, whatever Mamba holds |
