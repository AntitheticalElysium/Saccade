# Dreams with a moving camera

**For:** the user and Codex. 28 December 2026, written before any result. It is the step after AP1.6 on [the list agreed on 27 December](../../../saccade/design/EMBODIED.md): "watch 500 steps, imagine the next 500". Nothing is trained. It reads AP1.6's last checkpoint, once the card is free.

## Two questions

1. **Could the motor practise in these dreams?** AL1 will learn from dreams of about 15 steps, started from real moments. Does the body go where it would really go, do walls stop it, and is it paid when it would be?
2. **Does its memory hold a long dream together?** After 500 steps in a maze it goes on for 500 more with its eyes closed. This is a published test ([arXiv 2611.25610](https://arxiv.org/abs/2611.25610), Table 1), and it would show off the memory.

## The dream step

It was [the part missing for a camera](../20261222_shift_audit/AUDIT.md#10-the-dream-step-isnt-written-for-a-camera). The agent is told the commands and what it is asked for, and nothing else ([dream.py](dream.py)):

```text
the command ─► MOVE      the body's motion is drawn from the movement head, and carries the camera
              DRAW      the coarse view is drawn from noise, asking the memory what should be seen from there;
                        it looks somewhere, and the sharp crop is drawn
              MEASURE   each cell's distance is read from what was drawn: where the view will lie in the memory
              BE PAID   the reward is drawn, from what Mamba foresaw and what was drawn
              TAKE IN   Mamba takes the frame in, and the moment is filed: the code of life itself
```

- **A dream writes only in its own copies** of the memory, the belief, the record and the last frames ([AGENT.md](../../../saccade/design/AGENT.md), decision 2). Everything is carried from the maze's first step, never rebuilt.
- **It looks anywhere,** as in every judge of these mazes so far. AP1.6's eye passed its test only at the end of the training; AL1's dreams would use it.

## What is read, on the 96 held-out mazes

**Practice** (`reading.py practice`): from every 64th moment of each maze, a dream of 32 steps under the recorded commands: 1,440 dreams. Only the first payment counts.

**The published test** (`reading.py published`): the 48 small mazes, 500 steps watched, 500 imagined; `short`: 256 watched, 64 imagined.

**A dream goes on being asked for the same thing to its end.** In the recordings, the instruction changes exactly when the player is paid (Codex: all 245 times in these mazes' second halves), so following it would tell the dream when that happened.

**The same dream, told more or less.** This is what tells causes apart:

| The dream | What it isolates |
|---|---|
| **by itself** | everything together: what AL1 would get |
| **told its heading** at every step | the published models are told it too |
| **told its place** | the pictures alone |
| **told its place, with another maze's memory** | the control: is it *its own* memory, or would any maze do as well? |
| **in one jump, told the place** | what could be known at all: each view drawn straight from the moment it closed its eyes, without dreaming the way there (added on 29 December, after a trial on six mazes: nobody can draw a corridor that was never seen) |
| **awake, one step ahead** | what it foresees when it never stops seeing |
| the last picture held still; the average of what it watched | knowing nothing |

**Two pictures per step:** the one it *draws*, as a dream is; and the one it *expects*, the mean of all that could be there, in one pass from pure noise. The published models give means, so theirs compare with the second. Both are put into pixels by the agent's own decoder.

## Marks, set before any result

| | Passes: the whole 95% interval is | Fails: the whole interval is |
|---|---|---|
| **The body stays where it should:** within half a metre (one step) after 15 steps, by itself | over 90% of the dreams | under 90% |
| **Walls stop it:** the body stands in a wall | in under 1% of the first 15 steps | over 1% |
| **It is paid when it should be:** within two steps of the real payment, in the first 15 | over 80% | under 80% |
| **It isn't paid for nothing,** in dreams where the player wasn't | in under 5% | over 5% |
| **Its own memory holds the long dream,** against another maze's, told its place | worth over 1 decibel | holds 0, or is under it |

An interval that straddles a mark: we look at it together. A thing is touched from about half a metre, and a step is at most half a metre long: that is where the first mark comes from. The other limits are my judgement of what a teacher may get wrong.

**The published test has no mark.** Best published: 21.15 decibels for 500 steps, 24.72 for the short one; plain Mamba 17.02, a transformer 16.95. We show it if ours, told its heading, lies above with its whole interval.

## What each outcome would tell

| If | Then |
|---|---|
| Told its place, the pictures stay true; by itself, they don't | The motion loses it. The movement head learns beside the world and can be refitted alone, in minutes |
| Even told its place, they go wrong step after step | It is misled by its own pictures. That is the question left open for AL1 on 21 December (learning on its own dreams' contexts) |
| Another maze's memory serves as well | It dreams of *a* maze, not of this one. No AL1 before we know why |
| Place and pictures are right, the payments aren't | The reward heads misjudge drawn frames |
| All of it holds | AL1 can practise in dreams of this length, as designed |

## Added on 29 December, before its result: what breaks a long dream?

**What the long dream showed.** Told its place, its pictures fall from 31 decibels to 14 within 250 steps, under those of an average picture (19). Yet the same views, drawn *in one jump* from the moment it closed its eyes, stay at 25 to the end. So what it had watched is enough, and dreaming spoils it.

**The claim:** it takes its own inventions for evidence. Four sources bring the past into a picture, and in a dream all four fill with what it dreamt: the **memory** (filed moments), the **window** (the last four frames), the screen **record**, Mamba's **belief**. Which one misleads it?

**The test** (`reading.py sources`): the same 48 dreams, told their place, for 250 steps. One source at a time is dreamt while the other three stay as life left them; then one at a time stays while the others are dreamt. With all four left alone, a dream is the jump, by construction (tested).

| If | Then |
|---|---|
| One source alone, dreamt, breaks the dream as much as all four | It is the culprit, and the others are cleared |
| Leaving only the **memory** to life mends it | What was dreamt must not count as evidence. How far to trust a filed moment already has a place in the memory (its quality) |
| Leaving only the **record** or the **window** mends it | They were only ever seen clean, or nearly, in training: the question of noise on the past, open since November |
| Leaving only the **belief** mends it | Mamba is the one that gets lost, and it is Mamba that has to learn to go on with its eyes closed |
| Each of them breaks it a little | No single cause: it has never learned to go on without seeing |

**And one step further:** the same dream *resting on what it lived* in all four sources, but moving by itself, or told its heading. Does the body then keep its way?

## What follows from it, written before its result (29 December, 03:00)

**The culprit is the memory, alone:** with every source dreamt except the filed moments, the pictures stay at 27.5 decibels from step 65 to 250, against 18.6 with all four dreamt; no other source mends anything. What it dreams, it files as if it had seen it.

**So the same dream tests again** (`evidence`, `practice_evidence`), nothing told but what the published test tells, with one change, in two forms:
- **It files nothing.** The plainest form. It would fail where a dream changes its world (a stone set down, then left behind): it would forget its own deeds after four frames. Mazes can't show that.
- **It files in doubt.** Each filed moment already carries a quality: how much signal there was in the pass that wrote it, from 0.1 (pure noise) to 1. A dreamt view is drawn from pure noise, so its quality is 0.1, where a moment of life has 0.89. No new number, no rule about whom to believe.

| If | Then |
|---|---|
| Both keep the body's way and the pictures | The second is the one to keep: it is general |
| Only filing nothing does | The asker prefers the newest too strongly to heed a low quality. It has never met evidence of unequal worth, and has to learn it: the same lesson that doubtful places need (Codex, 28 December) |
| Neither does | Right pictures weren't enough for the body to find its way: the movement head is next |

The marks are those above; for the published test, its best number.

## What it can't say

- **The recorded commands are a good player's.** A motor that is still learning goes elsewhere, into walls more often.
- **The published test isn't quite the same for us.** Our mazes are our own recordings, as theirs are. While it watches, Saccade also gets exact positions and distances, which they don't; when it dreams, neither does. Our agent is larger (17 million weights against 8). And LPIPS, their fourth measure, needs another network's weights: to add before publishing anything.
- One agent, one seed.

## What is checked, on the processor

`bash run_tests.sh`: 11 tests, on real mazes, with the pilot's weights lent to AP1.6's agent.
- **A life lived frame by frame is what training was:** the same beliefs to a millionth and the same memory, across the 64th step, a payment included.
- **A dream told everything is life:** when what it draws is what was really there, it leaves the agent exactly as a real step does.
- **What is drawn is what training draws:** a frame's first pass gives the trainer's own output for it (2 parts in 10 million).
- **The body's motions** lead the camera along the recorded way, to the millimetre.
- **Nothing of what really followed reaches a dream:** with everything after the start falsified, a dream left to itself stays the same, picture for picture.
- **A dream leaves the real agent untouched,** to the last bit.
- **Do the tests notice mistakes?** I planted ten, one at a time, and each made a test fail: it turns the wrong way; left is right; the distances are never measured; its motion isn't felt; the memory is asked once per frame instead of at each pass; a dream writes in the real memory; what came of a command is never filed; Mamba's past is never renewed; another maze's memory reaches the denoiser but not Mamba; a dream gets a hint of the true reward.

## Cost

No training. My guess is about half an hour on the card for all three readings; the first one will tell.

## Files

[dream.py](dream.py): a life and its dreams · [reading.py](reading.py): what is read, and the tables · [test_dream.py](test_dream.py), [run_tests.sh](run_tests.sh)
