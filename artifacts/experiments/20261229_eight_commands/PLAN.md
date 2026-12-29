# Does the teacher's intention teach the motor to look walls up?

**For:** the user and Codex. 29 December 2026, written before any result. The user's go: 29 December, about 13:40. One training of about 95 minutes, on December's frozen world. AW1.6 waits.

## Why

December's maze motor remembers where things are for as long as you like, and a wall for about four steps ([diagnosis](../20261229_motor_diagnosis/RESULTS.md)). The older walls are in its memory, and it doesn't look them up. So it heads for the thing and gets stuck.

Its lessons are the teacher's *next command*. A wall that it no longer sees changes that command in only 19% of them in small mazes and 25% in large ones. It changes one of his *next eight* in 44% and 54%.

**The claim:** a motor that must say where the teacher is heading, and not only his next step, learns to look up the walls on the way.

## What changes: one thing

| | The control (training now) | This run |
|---|---|---|
| Lessons | Recorded walks only, 3 million | **The same walks, frames and requests** |
| What is learned at each | The teacher's next command | **His next eight,** each with an output layer of its own, all counting alike |
| How it plays | Its likeliest next command | The same: the later seven are never used |
| All the rest | December's motor, world, first weights, optimizer, 3,000 updates | The same |

It is how [Dreamer 4](https://arxiv.org/abs/2509.24527) teaches its policy (section 3.3, Eq. 9), and [SIMA](https://arxiv.org/abs/2404.10179) too. Nothing in it is about mazes.

**One difference from Dreamer 4.** Its players were doing the task, so their next eight commands could be read off the recordings. Our walkers weren't obeying the teacher. So each lesson is **his plan** ([plans.py](plans.py)): his command, the body moved as that command moves it, his next command from there, with only what he has seen by
then. When he really plays, he does what he had planned in 98% of the cases at the second command and 81% at the eighth when he knows where the thing is (94% and 65% when he explores). Read off the recordings, it would have been 82% and 36% (Codex, 24 December).

## Marks

Read on the same recorded walks and in the same games as the control, paired.

| | It learns to look walls up | It doesn't |
|---|---|---|
| **Older walls** (last seen more than 4 frames ago), deciding between left and right: how often the right side, 96 recorded walks of both sizes. December's motor: 52% in small mazes, 55% in large ones | At least 10 points more than the control, the whole interval over 0 | Less than 5 points more |
| **The score**, 48 small official mazes | More than the control, the whole interval over 0 | The interval holds 0 |

In between, we look at it together. Then 24 large mazes, for both, without a mark: December's motor scored 15.5 there.

**The competing explanations, and what tells them apart:**

- **It learns everything faster,** since a lesson says eight times more. Then recent walls, things in the open and exploring gain as much as older walls do.
- **It only sticks better to a direction.** Then the score rises and older walls don't. (Sticking alone was worth nothing: [diagnosis](../20261229_motor_diagnosis/RESULTS.md), section 1.)

## What each outcome would mean

- **It learns it:** AW1.6 gets the eight commands, and its corrected games stay out unless the control says otherwise.
- **It doesn't:** the lesson isn't what is missing. Then the gap is in how the motor reads its memory, or in Mamba not holding how places connect, which is the question that the user and Codex are working on.

## What it can't tell

One training, one seed: the intervals are over walks and mazes. December's world and motor, not AP1.6's. And his plans are his, not what a perfect player would do.
