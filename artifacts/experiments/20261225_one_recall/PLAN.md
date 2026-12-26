# One operation for every asker? · the plan

**For:** the user and Codex. 25 December 2026, evening. Follows [the recall panel](../20261225_recall_panel/RESULTS.md). Nothing is trained. The text down to "What it can't say" was written before any number; the last section after the worlds where choices are made, and before the worlds that judge.

**The question, from the user.** My proposal, "ask with the outside, bring back the inside", froze one direction. One could ask by the inside for the outside, by the outside for the outside, or by both. And Mamba isn't the only one who asks: so do the denoiser, the eye and the motor. Is one universal way of asking possible for all of them, or is it a fool's errand, because the brain itself has several kinds of query?

Two checks, in this order: what the brain does (from the literature), then whether *our* askers can live with one operation (this panel).

## What the literature suggests, and what it leaves to us

Three theories of human memory, built for three abilities, arrive at one operation: compare the question with every memory part by part, let each part count as much as attention gives it, choose in proportion, and read the total as familiarity (recall: [Raaijmakers & Shiffrin 1981](https://raaijmakers.edu.fmg.uva.nl/PDFs/Raaijmakers%20and%20Shiffrin%201981.pdf); categories: [Nosofsky 1986](https://doi.org/10.1037/0096-3445.115.1.39); recognition: [Nosofsky 1991](https://doi.org/10.1037/0096-1523.17.1.3)). The details, and what speaks against it, are in RESULTS.md.

It gives a candidate shape:

> **A question is an experience with parts missing.** Each part it holds, present or wished for, is compared with the same part of every memory, and counts as much as the asker says. Memory answers with the event, and with how strong the match was.

What it can't tell is whether that is enough for our agents.

## The test

**One function** (`askers.py`) with one likeness per part, the same for every asker and both worlds. An asker's own are its weights: at most five numbers, chosen on the monitor worlds. Each asker brings its own natural question, and the simulator says what was right.

| Asker | Its question | What is right |
|---|---|---|
| **World** (the denoiser) | How does that spot look now? A spot it hasn't had in view for its last frames | What stands there (Craftax); its look |
| **Eye** | Where will what I see surprise me? | Where the world's guess is most wrong, among the cells of one view |
| **Motor** | Where is what I want? A thing it has seen and has not in view | One stands within 2 cells or metres |
| **Motor,** the other way | What is this place good for? | The need that gets met there now |
| **Belief** | Is something good, or harm, coming within 8 steps? | Whether it comes |
| **Value** | How long until it goes well, from here, wanting this? | How long it takes |

**The parts.** *Outside:* a thing's look; the spot where it is; where I stand and face; the whole scene; the light. *Inside:* what I need; whether a need was met; the belief. Beside them, how long ago.

**Four ways of asking,** each with its own best weights: only from outside (my proposal), only from inside, from both, and a rule made for that asker alone (the newest sighting of the spot; the newest look-alike). Beside them, chance, and the most there is to get (the best sighting in memory; the belief read directly, without memory).

## Claims, rivals, and what would sink them

1. **One operation is enough.** *Rival:* some asker needs a mechanism of its own. *Sinks* if a rule made for one asker beats the operation by more than 3 points.
2. **No direction may be forbidden.** *Rival:* my own proposal: the outside is enough. *Sinks* if giving the inside too adds less than 3 points for every asker.
3. **Askers can share one comparison of looks.** *Rival:* each needs its own. *Sinks* if a reading of looks fitted to one asker's need beats the shared view by more than 5 points.
4. **A weight on recency replaces "the newest first".** *Rival:* the scan that our world reader does now, and people seem to do over the last few seconds, is a mechanism of its own. *Sinks* if the scan is more than 3 points better where a spot has changed.
5. **The strength of the match is an answer in itself.** It tells the eye where it will be surprised. *Rival:* how long ago the spot was seen says as much. *Sinks* if it is no better than that.

## Predictions, before any number

- World: the spot alone does nearly everything; light helps the look; nothing inside helps.
- Motor: the look finds things best. The need finds them too, wherever it was met before. Together a little better.
- What a place is good for: the place tells, in both worlds.
- Value: neither place nor need is enough; together they tell. This is where forbidding a direction costs most.
- Belief: the inside alone, as in the first panel, and the belief itself does better without memory.
- Newest first and a weight on recency: equal.
- The shared view of looks loses little.

## What it can't say

- **Whether a trained reader would find these weights,** or do better. It gives the shape of what can be asked, not the learning.
- **Whether two askers would disturb each other** when they learn together.
- Two worlds, one trained agent each. Craftax's map and the mazes' things are remembered exactly where they were; a robot's drift.

---

# Settled on the monitor worlds, before the judged ones

72 Craftax worlds and 48 mazes, which judge nothing. The held-out worlds (144 and 240) are read once, after this is committed.

## Where these worlds corrected me

| What I had | What was wrong | Now |
|---|---|---|
| A thing is imagined by its look alone | In Craftax 94% of the wrong picks were made at night: among 150,000 stored cells, some noise always resembles a tree | The question holds one more part: *in daylight* |
| **Claim 3:** one comparison of looks serves all | Looks as they were find a wanted thing (98% the right thing), looks freed from the light don't (88% at best); to recognise a place in another light it is the reverse (9 against 44%, first panel). Putting the tolerance in the question alone doesn't work either | A memory keeps its look **both ways,** side by side |
| **Claim 5:** the strength of a match tells the eye where it will be surprised | It hardly does (53 and 62%) | How much the recalled memories **disagree** does (59 and 71%); the two together best |
| One question is enough | The motor recalls the right thing nearly always, but in 30% of the cases (Craftax) it is no longer there | The answer can be **asked again:** what stands there now? |
| A second answer is trusted | In the mazes, where nothing goes out of date, that ruined the motor (86 to 55%) | It counts as much as the asker says, like everything else |
| Newest first was compared with too weak a weight on recency | The best weight was the largest I had offered | Larger ones offered |

## The claims, with the mark at which each sinks

1. **One operation is enough.** No rule made for one asker beats it by more than 3 points, in either world.
2. **No direction may be forbidden.** In each world, asking only from outside costs some asker at least 5 points, and so does asking only from inside.
3. **A look must be kept both ways.** (Craftax) Imagined in daylight, a thing is found by its look as it was at least 3 points more often than by its look freed from the light.
4. **A weight on recency replaces "newest first".** Where a spot has changed, it comes within 3 points of it.
5. **What comes back says how far to trust it.** Strength and disagreement together tell the eye where it will be surprised at least 3 points better than how long ago the spot was seen, in both worlds.
6. **Asking the answer again finds what is out of date,** at no cost where nothing is. At least 3 points in Craftax; no more than 1 point lost in the mazes.
7. **The belief doesn't need recall** for rewards, harm, or how long until a reward. Adding what is recalled to what it says by itself gives less than 2 points, for each question, in both worlds.
8. **One asker can use another's answer.** The value, hearing how far the motor's spot is, gains at least 2 points over the belief by itself (mazes).
