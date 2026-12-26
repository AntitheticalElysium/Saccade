# One memory, asked one way, by a whole agent: the readings

**For:** the user and Codex. Read on 26 December 2026 against the marks that [PLAN.md](PLAN.md) set before the run. **Readings, not verdicts:** what they mean for the design is to be decided together.
All tables come from what the judges saved, by `results.py`: [Craftax](readings-craftax.md), [the mazes](readings-maze.md).

**Where it stands:** both agents are trained, and read at a tenth and at a fifth of a training. All the planned readings are in.

**In short**

- **The world and Mamba live well with one memory and one way of asking.** Places are redrawn as well as by today's agent, and Mamba gets more from its past than today's does.
- **A new organ joined by itself.** What surprised, added half-way, is used by Mamba, above all to learn how fast one tires in its world. The broken organ, added at the same moment, is worth nothing to anyone.
- **The motor is the weak point.** In the mazes, another maze's memories cost it 2 points where our mark asks for 10. In Craftax it uses nothing older than a minute. No other weighting of its questions would help: what they hold, or what it does with the answers, is the trouble.
- **But in the mazes its recall is just starting.** Between a tenth and a fifth of the training, it learned to find again what an instruction had already led it to (from 2 points to 14), and one of its questions began to follow the instruction.
- **No wall and no separate key was needed so far:** nobody measurably undoes another's learning.

**Codex reviewed the test at the same time** (`20261226_memory_review`, not finished). Its own calculations of these readings give the same numbers. It found a mistake in my exam of the mazes and several things that I had missed. Where a result is Codex's, I say so, and whether I have made it again from its saved files.

## The test in one place

One agent per world, grown from nothing for a fifth of a training (5,000 updates, 5.1 million frames). It has **one memory with one key**, and three askers put their questions through **one formula**:

> score of a memory = sharpness × (share of each field × its likeness, added up) − recency × log(age)

| Asker | What it asks | What it gets back |
|---|---|---|
| **Denoiser** | 4 questions for each spot, among the sightings of that spot | its own notes on that spot |
| **Mamba** | 4 questions at each moment, over all earlier moments of its world | a view of the whole moment |
| **Motor** | 32 questions, four times over, over everything seen | the look, the moment, where it is from here |

The formula, the memory and its key are the same for all. What a question holds, how much each field counts, how sharp and how recent: each asker sets that for itself, at every moment. Nothing is assigned to anyone. The eye asks nothing (agreed). *Today's agent* is AP1.5 or December's maze agent **at the same age**: same games, same looks, same
noise, same first weights, but a key and a way of asking for each reader.

## The claims against their marks

| Claim | It falls if | Craftax | Mazes |
|---|---|---|---|
| **1. Nothing is lost** | the world's error is over 5% above today's at both checkpoints, on places long out of view, or on places that changed and were seen since | **Holds.** Out of view: 26% more error at a tenth, 12% less at a fifth. Changed: 22% more, then 11% less. The whole agent wobbles; for what it remembers it is level | **Holds.** Out of view: 4% more, then 10% less. From another angle: 4% more, then 9% less |
| **2. It learns to ask** | a search finds more than 3 points; or, where an old memory is needed, another world's memories cost the motor nothing measurable (mazes: less than 10 points) | The search finds nothing better. Another world's memories cost 3.6 points awake [1.9, 5.6]. **The letter of the mark holds, its point doesn't:** what is older than 64 steps changes nothing, at either age | The search finds nothing better. Another maze's memories cost 1.9 points [−0.2, 4.1]: **it falls** |
| **3. A new organ joins by itself** | what came and what surprised are ignored though they would help; or the broken organ matters | **Holds.** Mamba uses what surprised: without it, it loses 1.0 thousandths of a nat [0.3, 1.8], of the 2.4 that its whole past is worth. The broken one is worth nothing to anyone. The motor ignores the good ones, and no search says that they would help it | The motor ignores them all, and no search says that they would help it. Mamba has nothing to remember there |
| **4. The askers can share one key** | an asker's steps undo, on average, more than a tenth of what another's own steps gain | **Holds.** The motor's steps *help* the denoiser if anything: −6% undone [−15, +2]; for Mamba −7%, poorly known [−30, +21] | **Holds for the denoiser:** −6% [−26, +9]. Mamba can't be read: its own steps gain it next to nothing there |
| **5. Mamba learns the rules of its world** (Craftax) | late in a world, its forecast of the next reward is worse than today's; or another world's past costs it nothing measurable | **Holds, nearly all of it about sleep.** Better than today's by 3.0 thousandths of a nat [1.9, 4.1]; another world's past costs 2.0 [1.0, 3.2] | no claim |

Intervals: 95%, whole worlds drawn again. They say how much a reading would move with other worlds, **not with another training**, nor with another moment of the same training.

## What each gets from its memory, and how that grew

| | At a tenth | At a fifth |
|---|---:|---:|
| **Denoiser,** Craftax: error on places out of view without it, times larger (today's agent) | 15 (20) | 31 (30) |
| the same, places that changed | 8 (9) | 16 (13) |
| **Denoiser,** mazes: places out of view | 1.8 (1.9) | 2.7 (2.5) |
| **Mamba,** Craftax: what another world's past costs it late in a world, thousandths of a nat | 0.4 [0.1, 0.7] | 2.0 [1.0, 3.2] |
| the same, while the player sleeps | 1.4 [0.4, 2.7] | 9.4 [4.3, 15.5] |
| **Motor,** mazes: what another maze's memories cost it, in points, for things whose instruction has already paid | 1.8 [−2.2, 4.8] | **14.1** [8.9, 20.6] |
| the same, for things it has only seen | 1.5 [0.4, 2.6] | 0.7 [−1.0, 2.4] |
| **Motor,** Craftax: what it loses with its last 64 steps only, in points | 0.3 [−0.7, 1.4] | 0.3 [−0.8, 1.4] |

## Claim 1: as good as today's agent

| New over today's error | Craftax, at a tenth | at a fifth | Mazes, at a tenth | at a fifth |
|---|---:|---:|---:|---:|
| in view | 1.21 [1.19, 1.22] | 0.92 [0.91, 0.93] | 1.10 [1.09, 1.11] | 0.87 [0.86, 0.88] |
| **out of view** | 1.26 [1.19, 1.34] | 0.88 [0.83, 0.92] | 1.04 [1.02, 1.06] | 0.90 [0.87, 0.92] |
| **changed, and seen since** | 1.22 [1.13, 1.31] | 0.89 [0.80, 0.98] | | |
| from another angle | | | 1.04 [1.01, 1.07] | 0.91 [0.88, 0.95] |
| last seen in an earlier life | 1.02 [0.92, 1.13] | 1.08 [0.94, 1.24] | | |
| *out of view, compared with in view* | 1.04 [0.98, 1.11] | 0.95 [0.91, 1.00] | 0.95 [0.93, 0.97] | 1.03 [1.00, 1.06] |
| *changed, compared with in view* | 1.01 [0.93, 1.09] | 0.97 [0.87, 1.07] | | |

- **Neither the lag nor the lead is about memory.** At a tenth the new agent drew everything in Craftax some 20% worse, at a fifth 8% better, in view as well. Over the whole training the two agents' picture losses are level: new over today's, 1.00 to 1.02 in Craftax and 0.94 to 1.01 in the mazes, thousand updates by thousand updates. So one checkpoint wobbles by
  much more than the 6% that I had written, and the "12% less error" that I announced this morning was mostly a good moment. What is steady is how well each agent redraws what it *remembers* compared with what it *sees*: the same in both, to about 5%.
- **The mazes' first checkpoint was a bad moment** for the new agent: saved 25 updates after a jump in its loss, gone 25 updates later.
- **The main risk of the plan didn't show.** "Take the newest" was built into today's agent and had to be learned here. Where things changed and an old sighting misleads, the new agent does as well.
- **One odd moment: the first frame of a new life** (found by Codex, made again). Places last seen in an earlier life are undecided because two opposite effects meet there: in bright light the new agent makes 54% more error than today's [41, 67], in the dark 41% less [31, 50]. From the second frame on they are level (1.00 [0.87, 1.15], Codex). The hour goes on from one
  life to the next: in all 796 cases, the light at birth is exactly the light at the last death. So it could be recalled. Neither agent seems to, since each does well in one light only (Codex is testing that directly).

## Claim 2, the mazes: the motor has only begun to look for what it wants

How often it does what its teacher would do, and what it loses (points) when something is taken from it. "Unseen": for 65 steps or more, after it had been noticed, it was never large enough in view to be noticed again. (Counting only things of which not one pixel was in view, Codex finds the same: 12.9 points for those that have paid, 0.8 for the others.)

| | The thing asked for is in view (495 moments) | unseen, and this instruction has already paid here (1,597; 10 mazes) | unseen, and it hasn't (10,088; 42 mazes) |
|---|---:|---:|---:|
| as it is, at a tenth | 68% | 48% | 49% |
| **as it is, at a fifth** | **83%** [78, 88] | **57%** [49, 65] | **51%** [48, 53] |
| with another maze's memories | −14.1 [−18.7, −9.3] | **−14.1 [−20.6, −8.9]** | −0.7 [−2.4, +1.0] |
| its questions without its belief | | −6.7 [−11.1, −3.4] | −0.5 [−1.8, +0.8] |
| ... without the instruction | | −1.2 [−6.2, +2.0] | −0.3 [−1.9, +1.2] |
| ... without what came | | +0.1 [−0.4, +0.5] | 0.0 [−0.2, +0.1] |

- **By the mark, the claim falls.** Over all moments that need an old memory (9,591), it is right 44% of the time, and another maze's memories cost 1.9 points. December's motor lost 36 where the thing's old place decides, and was right 70% of the time (`20261224_maze_motor`, 8 mazes).
- **It understands the instruction:** when it sees the thing, it goes for it.
- **It finds again what the same instruction has already led it to** (seen after the readings). That shows in all 10 mazes, for memories 200 to 1,000 steps old, and within the same mazes: 16.6 points for things that have paid, 2.7 for the others. At a tenth of the training there was nothing (0.4); over all 10 mazes it grew by about 11 points [7, 17] (Codex). It gets there through its *belief*: by moments when it
  believed much the same. I had expected the instruction and the reward to be the way.
- **It has only begun to look for things that it has merely seen** (Codex's replays of 12 mazes, counted again). At a tenth, none of its 256 questions followed the instruction. At a fifth, the best one gives the thing 8.8% [4.9, 14.2] of its attention when it is asked for, and 3.3% [1.2, 5.9] when another is; spread evenly, it would be 0.3%. Its commands
  hardly follow yet: asked for one thing, then for the other, it is right both times in 4% of the pairs (1% at a tenth). December's motor: 41%, in a like test.
- **What it would find is there.** A plain picture of the colour asked for, coded by the agent's own eye, finds the right thing 73% [55, 85] of the time among the very memories that the motor was offered (Codex, not made again).
- **So the likely missing link is picturing what it wants,** one of the plan's risks. December's motor was given that picture in its questions. When Codex changes only that picture, its commands follow the new one nearly as well as when the goal itself is changed: right both times in 147 of 386 pairs, against 157.
- **Such a cold start is known.** [REALM, 2020](https://arxiv.org/abs/2002.08909) (section 3, *Initialization*): when what is retrieved is unrelated at first, the reader learns to ignore it, and the asker then gets no signal to improve, "a vicious cycle". They start by practising: given a sentence, find the text that it came from. That is our own principle, a part that
  asks for the whole. In people who had learned pairs of faces and scenes and were told which face to look for, the *scene* that went with it could be read in the brain before the search began ([Zhou and Geng, 2025](https://elifesciences.org/articles/104041), abstract only): a cue calls up the look of what was learned with it.

**Still open:** does it only need more time, since its recall has begun? Does it follow an answer when it gets a good one (Codex is testing that)? And how much is due to the world being young too: December's motor read a finished one, and also learned from its own games.

## The search: no other weights would do better

| | with its own weights | with the best found |
|---|---:|---:|
| Motor, Craftax: misses where an old memory is needed | 70.2% | 71.8% |
| Motor, mazes: the same | 52.2% | 54.2% |
| World, Craftax: error on remembered places, in % of what it is | 100 | 99.8 |
| World, mazes: the same | 100 | 100.4 |

Each field, the sharpness and the recency were turned up and down, for all the questions of an asker together; chosen on half of 24 worlds, read on the other half. So the motor doesn't lack a better weighting. *Limit:* this can't try out a better *wish*, which is what the mazes point to.

## Claim 2, Craftax: the motor uses the last minute, not what is older

After a fifth; moments awake only:

| | An old memory is needed (1,452 moments) | Recent will do (5,762) |
|---|---:|---:|
| as it is | 34.8% [32.1, 38.0] | 64.3% [62.7, 65.8] |
| with another world's memories | −3.6 [−5.6, −1.9] | −4.4 [−5.2, −3.5] |
| with nothing to ask | −2.8 [−5.1, −0.7] | −5.8 [−6.8, −4.8] |
| **with its last 64 steps only** | **−0.3 [−1.4, +0.8]** | +0.2 [−0.3, +0.6] |

- **What it recalls does matter, and all of it is recent.** Another world's memories also take away its own last minute; that is what costs.
- **There was something to use.** The expert it watches would lose 0.6 nats per moment without what is older than 64 steps (at most: a policy that has just been reset is also a little lost). In 40% of these moments, the expert who remembers and the one who forgets both walk, but in different directions.
- **It hasn't started,** and nothing moved between the two checkpoints.
- **It repeats itself too much** (seen after the readings): it gives its last command again in 34% of the moments that need an old memory, where that would be best in 21%. When the best is to walk another way than a moment ago, it keeps going 6 times out of 10. With nothing to recall it repeats 5 points less, so its memory adds a little to this. Part of it is to be
  expected: whoever knows less than its model exaggerates what is frequent.
- **Watching gives little reason to look back here.** Once someone is on the way, their last command tells the next one; an old memory matters only when they turn. This trap is known: [Wen et al. 2020](https://arxiv.org/abs/2010.14876) call it the copycat problem. [T4CT, November 2026](https://arxiv.org/abs/2611.40505) shows what it does to memory: in a simulated
  robot arm trained by watching, the colour to remember could be read in what memory returned 97% of the time, but the arm took that colour 39% of the time (chance: 20%). A second way out, trained to choose from the present view and the memory alone, brought this to 96 and 95%. (Read: the first in its sections 1 to 5, the second without its appendix.)

## Claim 3: what surprised is used by Mamba; the broken organ by nobody

| Left blank in Mamba's past (Craftax, 72 worlds) | costs, late in a world, thousandths of a nat | the same in a life's first sleep, where one tires three times faster, after 3 nights there or more (7 worlds) |
|---|---:|---:|
| what came | 0.3 [0.0, 0.6] | 14 [4, 23] |
| **what surprised** | **1.0** [0.3, 1.8] | **51** [31, 74] |
| both | 1.2 [0.4, 2.1] | 57 [35, 80] |
| its belief | 2.5 [0.7, 4.7] | 118 [59, 179] |
| all three | 2.4 [0.6, 4.6] | 118 [56, 181] |
| **the broken one** | 0.0 [−0.0, 0.1] | 0 [−2, 1] |

- **What surprised joined by itself,** 2,500 updates before the end. The broken one joined at the same moment, and nobody uses it.
- **A rule and an event travel by different fields,** and nobody assigned that. How fast one tires here comes in good part through what surprised. "Have I been paid for this already?" comes mostly through what came: hiding it in that one memory multiplies the odds of a second payment by 1.61, hiding what surprised by 1.25, removing the memory by 1.70 (Codex's edits, scored
  again).
- **Everything needs its belief:** without that field, its past is worth nothing. (It was blanked as a cue and as an answer at once; this can't tell which one counts.)
- **Its four questions have become different:** two lean on surprises and look far back (some 340 steps on average), one on its motion, one on its belief.
- *Control:* handed its own past with nothing blanked, its beliefs don't move at all.

What each asker's questions lean on, in %, in Craftax and in the mazes (the starts were drawn at random):

| | look | sharp look | light | motion | command | display, instruction | belief | what came | what surprised | **broken** | where, stood |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Denoiser, start | 11, 12 | 9, 10 | 12, 11 | 9, 6 | 7, 4 | 7, 8 | 7, 7 | 11, 11 | 12, 16 | **16, 15** | |
| after a fifth | **40, 24** | 17, 11 | 10, 9 | 6, 7 | 5, 7 | 3, 6 | 4, 3 | 7, 12 | 5, 15 | **3, 6** | |
| Mamba, start | | | 7 | 16 | 10 | 9 | 12 | 5 | 19 | **23** | |
| after a fifth | | | 6, 5 | 17, 12 | 8, 6 | 12, **41** | **21**, 10 | 6, 2 | 21, 10 | **10, 14** | |
| Motor, start | 10 | 9 | 7 | 7 | 6 | 9 | 8 | 8 | 6 | **8** | 19 |
| after a fifth | 8, 6 | 10, 6 | 5, 4 | 8, 5 | **16**, 5 | 6, 9 | 7, 6 | 6, 6 | 4, 4 | **3, 4** | 26, **45** |

- **The broken organ:** all turned away from it, in 2,500 updates. For the motor, blanking it changes nothing in either world. Mamba in the mazes let go of it least; its whole past changes its reward forecasts by nothing measurable there, so it had little reason to choose.
- **What came, what surprised:** blanking them costs the motor nothing in either world, and turning them up doesn't help it. (A share alone proves nothing: a question may give weight to a field that is the same in every memory.)
- **The user's split between two kinds of evidence appears by itself, clearly in Craftax:** the denoiser went from 20 to 57% on the look and the sharp look, Mamba from 45 to 60% on belief, display, outcomes and surprise, and the motor uses both. In the mazes the denoiser went from 22 to 35%, and Mamba from 45 to 63%, most of it on the instruction. The
  denoiser hasn't turned to the light in either.

## Claim 4: they live together

- **The motor's steps on the shared key don't undo the denoiser's gains,** and nobody undoes the motor's (0%), in both worlds.
- *What this reading leaves out:* the motor pulls 17 times harder on the key than the denoiser in Craftax, 43 times in the mazes. The optimizer divides each step by the whole pull, so the denoiser's own steps are smaller than they would be alone. That would show as a loss in claim 1, and doesn't.

## Claim 5, Craftax: it has learned to ask about sleep, and hardly about anything else yet

| Next reward, thousandths of a nat, late in a world | At a tenth | At a fifth |
|---|---:|---:|
| its loss (today's agent's) | 211.1 (212.3) | 170.9 (173.9) |
| asking another world's past costs | 0.4 [0.1, 0.7] | 2.0 [1.0, 3.2] |
| asking nothing costs | 1.2 [0.9, 1.6] | 2.3 [1.1, 3.7] |

- **What memory gives grows with the world's age too,** from 1.3 before step 256 to about 2.4 after step 1,024: what learning the world's rules should look like. Another world's past costs today's agent 0.05 [−0.04, 0.15] at the same age (Codex), and 0.1 at the end of its training.
- **Being better than today's agent proves nothing about memory:** the lead is already there in the first 64 steps of a world, when there is no past to ask.

**What it remembers** (seen after the readings, from the same saved forecasts): 1.8 of the 2.0 are lost while the player sleeps. Two things come apart:

- **An event: "have I been paid for this already?"** Waking up is rewarded once in a life. When it is, another world's past costs **1.03 nats** [0.80, 1.30] if that world's player had already been paid in its present life, and 0.13 [0.00, 0.27] if it hadn't. Codex took that one memory away and left all the others: Mamba then gives a second payment 1.70 times the odds
  [1.63, 1.79]; without its neighbour in time, 1.07 (made again). Most of it is carried by what came.
  *I had predicted that this would be absent at a tenth, before "what came" had joined. It was there, five times weaker (0.22 [0.17, 0.28]):* Mamba had first carried it in some other field.
- **A rule: how fast one tires here,** learned over the nights. In a life's first sleep, what asking nothing costs, in thousandths of a nat per step:

| One tires every | no earlier life has woken in this world | 1 or 2 have | 3 or more |
|---|---:|---:|---:|
| 10 steps, *at a tenth of the training* | 0 [−3, 6] | −11 [−25, 2] | −12 [−18, −7] |
| 10 steps, at a fifth | 8 [3, 29] | 66 [28, 135] | **125** [70, 180] |
| 30 steps, as usual, at a fifth | −1 [−4, 1] | −1 [−4, 3] | −2 [−7, 3] |

  Where the world is as usual, its past adds nothing to what Mamba knows anyway. Where one tires three times faster, its past is worth more with each night lived there, and that was learned between the two checkpoints. *Caution:* these are 14 worlds, and half of them make most of the total. The other speeds (20, 45, 60 steps) are in the tables, and less clear.
- **A first sign on how hard zombies hit,** which I had missed (Codex, not made again): with the past of a world where they hit as hard as here, rather than otherwise, Mamba foresees an attack's cost better by 0.020 nats [0.009, 0.031]. It shows on 1,243 attacks, not over all steps.

## Is a fifth of a training long enough?

**For the world and Mamba:** to see their memory, yes; to see all of it, no: what they get from it was still growing. **For the motor, no.** In the mazes its recall appeared between the two checkpoints; in Craftax it hasn't. Whether it needs time or a better start is the question to settle before going on to the end.

## What to decide, together

1. **The motor: does it need time, or a start?** *Proposed:* both agents go on exactly as they are for another fifth of a training (about 5 hours for the mazes, 4 for Craftax and 2 of readings; nothing to write), with the mark as it stands: where an old memory is needed, another maze's memories must cost 10 points. If they do, it needed time. If they don't, it needs a start, for
   instance practice at recalling from its own experience, with no picture handed over. In Craftax: does it begin at all? If it doesn't while the mazes' does, the lessons are the likelier trouble there, not the way of asking. The same hours read claims 1 and 5 at two more ages.
2. **Before any full training, repairs:** store with each moment the command that was given at it; leave the sleeping moments out of the motor's lessons; let the averages learn from a block after it has been used.
3. **Then,** which form goes on to the end.

## Mistakes of mine

- **The mazes' exam used the wrong teacher** (found by Codex). When he explores, he keeps an aim from earlier steps; the one who gave the lessons chooses afresh at every step. They disagree on 3,615 of 21,429 moments. The labels are made again (`needs_maze.py`): the same as the lessons' at all 720,000 points. Claim 2 falls with either: 2.4 points with the
  old one, 1.9 with the right one.
- **"The last 64 steps only" and "only what shows the thing" aren't clean tests.** They leave few memories within reach, and "nothing" keeps its full weight against them. In the mazes, losing the old memories alone costs more (4.8 points) than having another maze's (1.9), which is a sign of it. In Craftax it costs nothing in spite of that, so the
  conclusion there stands.
- **A moment is stored with the wrong command** (found by Codex). Each row holds the command that led *into* the moment, and the outcome of the command given *at* it. "What did I do here, that went well?" can't be read in any one memory. It may be part of why the motor ignores outcomes.
- **One checkpoint wobbles far more than I said** (claim 1).
- **Sleep.** While the player sleeps, Craftax ignores its commands, so what the expert would "rather do" means nothing. I had not left those moments out: they are 19% of the lessons that the motor was given in training, and 40% of the held-out moments that I had counted as needing an old memory. Both readings are in the tables; they agree.
- **The mark of claim 2 was too weak for Craftax.** Another world's memories take away the last minute along with the rest.
- **The averages by which each field is centred and scaled take in a block's own later frames,** in training only (Codex). It measured changes of 0.004 at most in the motor's scores, and none in its choices.
- **The search broke through its memory limit** at its second half, for having been rehearsed on a tiny set only. It was run again in two halves; nothing measured changed.

## What this can't tell

One seed, a fifth of a training, and a motor that watches and doesn't play.
