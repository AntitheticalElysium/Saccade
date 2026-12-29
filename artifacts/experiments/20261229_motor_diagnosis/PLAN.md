# What is wrong with the maze motor?

**For:** the user and Codex. 29 December 2026. Written before any result of the live games below. Nothing is trained.

**The question (the user's):** I had recommended that AW1.6 also learn from its own games, corrected by the teacher. December's motor already did, for a third of its lessons, and it still loses games by turning left
and right on the spot. So first: what is the actual problem? Is it one of intention?

## What December's saved games already say

From its 24 small official games and 96 recorded walks it never saw (`stuck.py`):

- **It spends 28% of its steps turning left and right on the spot,** 40 to 94% in the games it loses. The teacher would keep to one side throughout.
- **Everywhere else it is as good as on recorded walks.** So it isn't lost in unfamiliar situations in general.
- **It gets stuck at detours:** the thing asked for is almost straight ahead, behind a wall, and the way there starts behind its back. To take it, it must turn away from the thing. In those places it turns back toward the
  thing in 71% of its turns, and gives both sides about the same probability.
- **It could have kept an intention:** two of its eight layers read its own thoughts of the last four steps. Nothing in its lessons asks for it. The right answer to "what would the teacher do next?" depends on the place, the
  maze and the thing, never on what the motor chose a moment ago.

Two explanations fit all of this:

1. **Intention.** It knows enough to get out, but decides afresh at every step, so a doubt becomes a trap.
2. **The way round.** It doesn't know which way leads around the wall. December's reading on old walls points there (34.7% like the teacher where they decide, the same without its memory).

## The test: the same motor, one thing changed in what it does

It sees, remembers and thinks as it did. Only the command that is given changes (`steer.py`):

| | What is given | What it adds |
|---|---|---|
| **As it is** | its likeliest command | |
| **Holds** | once it begins to turn on the spot, it can't turn the other way before it has gone half a metre or is asked for something else; the likeliest of its other commands is given | persistence, nothing about the maze |
| **Told** | when it and the teacher both turn, the teacher's side | the way, and persistence with it (the teacher keeps to its side) |
| **Drawn** | a command drawn from its own probabilities | only chance, which breaks loops |
| **Hidden** | the teacher's command while the thing is known but out of view | all that this situation costs |
| **Explores** | the teacher's command while the thing hasn't been noticed yet | all that exploring costs |

48 official small mazes (the 24 of December and the next 24), 1,000 steps, the same looks and noise for every change until the commands differ. Then *as it is*, *holds* and *told* in the 24 large ones, 4,000 steps.
These are measuring instruments: none of them is a proposal for Saccade.

**The harness** replays 8 of December's games command by command when nothing is changed (`./run.sh check`: 250 of 250 steps in each).

## Marks

G(x) is the gain in score over *as it is*, paired by maze, with a 95% interval over mazes.

| Reading | Mark |
|---|---|
| **Intention is what is missing** | G(holds) above zero, and at least two thirds of G(told) |
| **The way round is what is missing** | G(told) above zero, and G(holds) under a third of it |
| Both | in between |
| Turning on the spot is a symptom, the games are lost elsewhere | G(told) not above zero |
| Only a loop of always taking the likeliest command | G(drawn) at least two thirds of G(holds) |

G(hidden) and G(explores), against the teacher's own score in the same mazes, say how much of the whole loss lies in each situation.

## What it would mean for corrected games

- **If intention is missing,** lessons on the next command don't contain it, whether they come from recordings or from its own games.
- **If the way round is missing,** such lessons can teach it, and the question becomes whether recordings show enough of those moments: 2% of them, against 26% in its own games.

## What this can't tell

It is December's motor: one training, another world than AP1.6, eight copies of one token, a picture of the thing asked for. What AW1.6 shares with it is the kind of lesson: one next command.
And it learned from corrected games. How it would play without them is a separate question, which this test doesn't answer.

---

# The second question: does it need its own games, corrected?

*Written at 12:45, before any result of this part. By then I had read `as it is` (48 mazes), the first 12 mazes of `holds`, and the walks of the next paragraph.*

**What those first readings suggest.** *Holds* doesn't help in its first 12 mazes (133 rewards against 180). Followed on the map, the motor then paces up and down the corridor beside the thing instead of turning on the spot. And on recorded walks, where nothing it does matters, it is like the teacher in 85% of the
moments when the way there starts within 30 degrees of the thing's own direction, and in 8% when it starts behind its back. So a sharper form of explanation 2: **it heads for where the thing is, not for the way there.** The conditions still running are the test of that, with the marks above.

**The claim (the user's doubt):** the motor doesn't need corrected games.
**The competing one:** it plays at all only because it was corrected where its own mistakes led it. None of our maze motors that only watched could play (0 to 0.8), but each differed from December's in other ways: no belief, no thoughts of its own, or a world still growing.
**The control that separates them:** December's motor trained once more with everything the same (world, first weights, order of the walks, number of lessons, schedule), but its own games never join the lessons (`watch_only.py`). It still plays the same practice mazes at the same moments, so the two can be
compared all along. One training of about 80 minutes.

| Reading, on the 48 small official mazes, paired by maze | Mark |
|---|---|
| **Corrected games aren't needed** | The whole 95% interval of (watched only - corrected) is over -4, a quarter of the score |
| **They matter** | The whole interval is under 0, and the loss is 4 or more |
| Unresolved | anything else: one training each can't tell |

Also read: the practice games of the last ten rounds (60 of each size, the same mazes for both), and whether the failing skill, the way that starts behind its back, differs between them on recorded walks.

**What it can't tell:** what corrected games would add to a motor that finds its way around walls; and how much of a difference is the luck of one training.

---

# A teacher with one defect

*Written at 12:48, after four trial mazes of the player below (10.2 rewards; I hadn't looked at how it moves).*

**The idea.** If the motor doesn't use walls it no longer sees, its hesitation needs no lack of intention: facing the wall, it turns to go around it; the wall leaves its view and is forgotten; the straight way looks open again, and it turns back.
**The test, without any network:** the teacher itself, which never hesitates, made to forget the walls out of its view while it heads for a thing it knows (`forgets.py`). It still remembers the things and what it has searched. It holds no intention either: like the teacher, it decides afresh at every step.

| If forgetting walls is the motor's defect | Mark |
|---|---|
| This player hesitates too | It is stuck in at least 15% of its steps (the motor 26%, the teacher should be near 0) |
| It hesitates where the motor does | Its thing lies nearer to straight ahead, behind a wall, with the way there starting far to the side, as in the motor's stuck places |
| The motor loses the same mazes | The two scores go together over the 48 mazes, more than the motor's goes with the teacher's |

**If it plays well,** the motor's hesitation has another cause. With walls kept for 64 steps it should play almost like the teacher (52 against 72 in large mazes in December).

---

# A longer hold

*Written at 12:52, after `holds` was complete (15.6 against 16.3: nothing gained, though it is no longer stuck on the spot) and before any other condition.*

**The objection:** half a metre may be too short to call an intention. **Holds 2 m** is the same rule until it has gone a whole square. If intention is what is missing, the longer hold should gain where the short one didn't. The mark is the same: two thirds of what *told* gains.

---

# *Told* was a flawed instrument; two cleaner ones

*Written at 12:56, after the first 12 mazes of `told` (187 rewards against 180) and a look at them, and after the forgetful teacher's score (10.1); before any result below.*

**The flaw.** `told` corrects the side only when both turn. Facing the right way, the teacher says "forward", the motor turns away, is turned back, turns away again: 88 to 99% of the steps of the games it loses are that loop, which my rule made. It is stopped and will not be read.
**Instead,** the teacher's whole command, where the thing is known and out of view:

- **detours:** only where the way there starts 60 degrees or more from the thing's own direction;
- **no detours:** only where it starts less than 60 degrees from it;
- **hidden** (as planned): in both.

| If going around is what the motor lacks | Mark |
|---|---|
| Detours carry the loss | G(detours) is at least two thirds of G(hidden), and more than G(no detours) by an interval above zero |

**If both gain about the same,** it is weak at everything it must remember, and detours are only where that shows. The shares of steps taken over are reported beside the gains. *Holds* and *holds 2 m* are now set against G(hidden): two thirds of it would mean that intention is what is missing.

**Dropped:** `drawn`. The pilot's own log answers it: in its last ten rounds of practice, 60 small mazes with commands drawn from its probabilities, it scored 16.3; taking the likeliest, 16.3 in the 48 official ones.

---

# How long does the motor remember a wall?

*Written at 13:08. By then I had read, on recorded walks (`in_memory.py`): where the wall that decides between left and right was last seen in the last 4 frames, the motor takes the right side in 85%; 5 to 16 frames ago, 58%; 17 to 64, 43%; longer ago, 34%. Four frames is the span of its direct view of the past (the
window of the world's layers). A planner fed with its stored points is right in 97 to 100%.*

**Prediction, before it is run:** a teacher that remembers walls for 4 steps scores about what the motor does, 13 to 20; one that remembers them for 16 steps, clearly more (over 20). If the first plays like the teacher (27), four frames of walls are enough in these mazes, and the motor's loss has another source.

*Added at 13:15, once the small mazes were read (4 steps: 13.5; 16 steps: 26.5; both as predicted), before the large ones:* in the 24 large mazes the motor scored 15.5 [8.1, 24.2] and the teacher 73.4. If the same four frames explain it there, the teacher that remembers walls for 4 steps should score within the motor's
interval, and the one that remembers 16 steps clearly over it. (Walls for 64 steps: 52 in December.)
---

# Likeliest or drawn

*Added at 15:22, after 24 of the control's 48 official games (8.4 rewards against December's 16.5) and its practice games (last ten rounds, small mazes: 13.9 against 16.3).*

**What I saw.** The official games take the motor's likeliest command. In some of them the control turns on the spot in one direction from beginning to end, which no recorded walker ever did. In practice games, commands are drawn from its probabilities, and it plays almost as well as December's.
**So both motors also play the 48 official mazes with drawn commands.** The mark set at 12:45 was for the likeliest command, December's way of scoring, and it is read as it was set. The second reading says how much of the difference is a loop that chance would break. AW1.6 is planned to draw its commands in its own games; its official score had no rule yet.
