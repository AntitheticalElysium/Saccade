# One memory, asked one way, by a whole agent: the readings

**For:** the user and Codex. Read on 26 December 2026 against the marks that [PLAN.md](PLAN.md) set before the run. **Readings, not verdicts:** what they mean for the design is to be decided together.
All tables come from what the judges saved, by `results.py`: [Craftax](readings-craftax.md), [the mazes](readings-maze.md).

**Where it stands:** both agents are trained, and read at a tenth and at a fifth of a training. All the planned readings are in. The mazes' agent then went on, unchanged, to two fifths ([Another fifth](#another-fifth-the-mazes-is-time-all-it-needs), read in the night of the 26th). Everything else on this page is about the first fifth.

**In short**

- **The world and Mamba live well with one memory and one way of asking.** Places are redrawn as well as by today's agent, and Mamba gets more from its past than today's does.
- **A new organ joined by itself.** What surprised, added half-way, is used by Mamba, above all to learn how fast one tires in its world. The broken organ, added at the same moment, is worth nothing to anyone.
- **The motor is the weak point.** In the mazes, after a fifth, another maze's memories cost it 2 points where our mark asks for 10. In Craftax it uses nothing older than a minute. No other balance between its fields would help. It can't yet picture what it wants, and it hardly acts on the right memory when it is handed one.
- **But in the mazes its recall grows with training, with nothing added.** Between a tenth and a fifth it learned to find again what an instruction had already led it to (from 2 points to 14, then 25 at two fifths). At two fifths it begins to find what it has only seen. Where an old memory is needed, another maze's memories now cost it 5.5 points: more than before, and still short of our mark of 10.
- **No wall and no separate key was needed so far:** nobody measurably undoes another's learning, and the shared key is still practically the untrained one.
- **Focus and depth were learned where they serve** ([read afterwards](#how-each-asker-asks)): the denoiser chains its questions, Mamba splits its own between the gist and single moments. The motor does neither.

**Codex reviewed the test at the same time** ([its review](../20261226_memory_review/RESULTS.md)). Its own calculations of these readings give the same numbers. It found a mistake in my exam of the mazes and several things that I had missed or misread. Where a result is Codex's, I say so, and whether I have made it again from its saved files. *This page was corrected
after its final report,* on the afternoon of the 26th.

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
| **1. Nothing is lost** | the world's error is over 5% above today's at both checkpoints, on places long out of view, or on places that changed and were seen since | **Holds.** Out of view: 26% more error at a tenth, 12% less at a fifth. Changed: 22% more, then 11% less. A slow start, then a little better | **Holds.** Out of view: 4% more, then 10% less. From another angle: 4% more, then 9% less (at two fifths: level) |
| **2. It learns to ask** | a search finds more than 3 points; or, where an old memory is needed, another world's memories cost the motor nothing measurable (mazes: less than 10 points) | The search finds nothing better. Another world's memories cost 3.6 points awake [1.9, 5.6]. **The letter of the mark holds, its point doesn't:** what is older than 64 steps changes nothing, at either age | The search finds nothing better. Another maze's memories cost 1.9 points [−0.2, 4.1]: **it falls** (at two fifths: 5.5 [1.8, 8.9], still short) |
| **3. A new organ joins by itself** | what came and what surprised are ignored though they would help; or the broken organ matters | **Holds.** Mamba uses what surprised: without it, it loses 1.0 thousandths of a nat [0.3, 1.8], where hiding its belief, what came and what surprised together costs 2.4. The broken one is worth nothing to anyone. The motor ignores the good ones, and no search says that they would help it | The motor ignores them all, and no search says that they would help it. Mamba has nothing to remember there |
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
| *what being hidden adds: out of view* | 1.31 [1.17, 1.47] | **0.81** [0.71, 0.92] | 1.02 [0.99, 1.05] | **0.91** [0.87, 0.94] |
| *... changed* | 1.22 [1.11, 1.33] | 0.89 [0.77, 1.00] | | |

- **A slow start, then a little better than today's agent.** How well an agent draws anything at all moves a lot from one checkpoint to the next (in view, 21% worse, then 8% better), so the last rows ask something narrower: how much does *being hidden* add to a place's error? A third more than for today's agent at a tenth in Craftax, a fifth less at a fifth. In the mazes:
  the same, then a tenth less. *I had concluded that memory itself was level in both agents, by dividing by the error in view, as if both errors were of one kind. Codex objected, and was right.* The gain is clearest on places that changed within the present life: 30% less [16, 42] (Codex's split).
- **In the mazes the lead didn't last:** still there at three tenths, gone at two fifths ([below](#another-fifth-the-mazes-is-time-all-it-needs)).
- **One checkpoint of one training,** all the same: over the whole training, the two agents' picture losses are level (new over today's, 1.00 to 1.02 in Craftax, 0.94 to 1.01 in the mazes, thousand updates by thousand updates).
- **In the mazes, floors and walls make four fifths of the gain** (Codex). On the things themselves, out of view for 65 steps, the two agents are level: 0.99 [0.94, 1.04].
- **The mazes' first checkpoint was a bad moment** for the new agent: saved 25 updates after a jump in its loss, gone 25 updates later.
- **The main risk of the plan didn't show.** "Take the newest" was built into today's agent and had to be learned here. Where things changed and an old sighting misleads, the new agent does as well.
- **One odd moment: the first frame of a new life** (found by Codex, made again). Places last seen in an earlier life are undecided because two opposite effects meet there: in bright light the new agent makes 54% more error than today's [41, 67], in the dark 41% less [31, 50]. From the second frame on they are level (1.00 [0.87, 1.15], Codex). The hour goes on from one
  life to the next: in all 796 cases, the light at birth is exactly the light at the last death. So it could be recalled. Codex tested that on 35 early rebirths: the last frame before death tells bright from dark almost fully (94%), the first forecast of the new life hardly at all (0.4% in today's agent, 1.5% in the new one). Both guess the same middling light.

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
- **One missing link is picturing what it wants,** one of the plan's risks. December's motor was given that picture in its questions. When Codex changes only that picture, its commands follow the new one nearly as well as when the goal itself is changed: right both times in 147 of 386 pairs, against 157.
- **The other is acting on what comes back** (Codex, counted again). With the right picture forced into its questions, a question gives the thing 30% of its attention instead of 2, and the motor is right both times in 19 pairs of 386 instead of 17. Handed the right memory itself: 18. A wrong one: 12. I had named the first link only.
- **Such a cold start is known.** [REALM, 2020](https://arxiv.org/abs/2002.08909) (section 3, *Initialization*): when what is retrieved is unrelated at first, the reader learns to ignore it, and the asker then gets no signal to improve, "a vicious cycle". They start by practising: given a sentence, find the text that it came from. That is our own principle, a part that
  asks for the whole. In people who had learned pairs of faces and scenes and were told which face to look for, the *scene* that went with it could be read in the brain before the search began ([Zhou and Geng, 2025](https://elifesciences.org/articles/104041), abstract only): a cue calls up the look of what was learned with it.

**Still open:** does it only need more time, since its recall has begun? Lessons in which the memory decides more often? A better start? And how much is due to the world being young too: December's motor read a finished one, and also learned from its own games.

## The search: no other balance between the fields would do better

| | with its own weights | with the best found |
|---|---:|---:|
| Motor, Craftax: misses where an old memory is needed | 70.2% | 71.8% |
| Motor, mazes: the same | 52.2% | 54.2% |
| World, Craftax: error on remembered places, in % of what it is | 100 | 99.8 |
| World, mazes: the same | 100 | 100.4 |

Each field and the recency were turned up and down, for all the questions of an asker together; chosen on half of 24 worlds, read on the other half. So the motor doesn't lack a better balance. *Limit:* this can't try out a better *wish*, nor a balance for each question apart. *A mistake of mine:* the sharpness should have been turned too, and never was. It had the same name
in the program as a field ("sharp", the sharp look), which was turned twice in its place. What sharper or softer questions do is read [below](#how-each-asker-asks).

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
- **Everything needs its belief:** without that field, its past is worth nothing. It counts as an answer, not as a cue ([below](#how-each-asker-asks)).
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
- *Read afterwards:* for all that pulling, the key has hardly moved ([below](#how-each-asker-asks)).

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
- **How hard zombies hit: no.** Codex found a first sign (the past of a world where they hit as hard as here helps on attacks), and it went away when worlds with the usual setting were left out. The rule about tiring stays: 0.033 nats per step [0.017, 0.048] better with the past of a world that tires as this one does.

## How each asker asks

*Read on the afternoon of the 26th, at the user's questions: what does each field do for each asker, and what of focus and depth? On the finished agents, nothing trained (`anatomy.py`): 48 worlds and 48 mazes for the denoiser and the motor, 72 worlds and 24 mazes for Mamba. The plan had left focus and depth out of the test.*

**What each field is worth, as part of a question** (Craftax; the share it has, and what is lost when it counts for nothing and the others share its weight):

| | Denoiser: % more error on remembered places | Mamba: thousandths of a nat, late in a world | Motor: points, awake |
|---|---:|---:|---:|
| look | 40%: **+514** [417, 674] | | 8%: 0 |
| sharp look | 17%: +3 [1, 5] | | 10%: 0 |
| light | 10%: **+11** [6, 17] | 6%: 0.1 [−0.1, 0.3] | 5%: 0 |
| motion | 6%: +2 [1, 3] | 17%: 0.0 [−0.1, 0.1] | 8%: 0 |
| command | 5%: 0 | 8%: −0.1 [−0.3, 0.1] | 16%: 0.6 [0.1, 1.1] |
| display | 3%: +1 [0, 2] | 12%: 0.2 [−0.1, 0.4] | 6%: −0.3 [−0.4, −0.1] |
| belief | 4%: +2 [0, 4] | 21%: 0.2 [−0.1, 0.6] | 7%: 0 |
| what came | 7%: +2 [1, 4] | 6%: −0.1 [−0.4, 0.2] | 6%: 0 |
| what surprised | 5%: 0 | 21%: **0.8** [0.3, 1.4] | 4%: 0 |
| the broken one | 3%: 0 | 10%: 0.0 [−0.1, 0.0] | 3%: 0 |
| place: where, stood | (it asks its own spot) | | 26%: 0 |
| recency | +22 | −0.3 [−0.6, 0.0] | +1 |

- **The denoiser asks by the look.** Without it, its error is six times larger (out of view, 18 times).
- **It would lose by a wall.** With what is seen alone (look, sharp look, light), 51% more error out of view in Craftax [21, 98], 12% in the mazes [7, 17], though no single contextual field is worth more than 5%.
- **Mamba asks by what surprised it, and reads its belief.** Its belief costs 2.5 when it is blanked everywhere, and nothing measurable when it is only taken out of the questions: it counts as an answer, not as a cue. What surprised is the reverse: 0.8 of its 1.0 is lost by taking it out of the questions.
- **In the mazes** the denoiser's only cue of weight is the look (+11% [7, 16]), and the motor's are places (where: 1.1 points, stood: 1.5).

**Focus: one memory, or a blend?**

| | Within its reach | A question blends | The best memory's weight | Only the best one | Four times softer |
|---|---:|---:|---:|---:|---:|
| Denoiser, Craftax; mazes | 69; 198 sightings of its spot | 12; 8 | 27%; 40% | +27% error out of view; +11% | 12 times the error; +47% |
| Mamba, Craftax, question by question | 1,896 moments | 321, 333, 27, **5** | 10, 8, 25, **54%** | +0.3 [−0.3, 0.8] | +1.2 [0.2, 2.5] |
| Motor, Craftax; mazes | everything (8,192 drawn) | 66 to 151, from 12 to 26 moments; 58 to 213 | 13 to 23%; 9 to 26% | 0; 1 point | 0 to 1 point; 1 to 2 |

- **Focus is learned, asker by asker and question by question.** Mamba's four questions split by themselves: two take in the gist of some 330 moments, one about 27, one about 5.
- **And it changes with the moment.** The question that finds the single paid waking is the widest of the four: it blends some 420 moments on ordinary steps, narrows to about 9 when the player wakes, and gives 40% of its weight to that one memory among the 1,900 (from Codex's replays, 1,216 later wakings).
- **The denoiser is well tuned:** sharper or softer, it does worse, in both worlds.
- **The motor's questions are a blur:** a hundred memories, from the last moments. It hardly matters to it whether they are sharpened.
- **Several memories at once, kept apart:** that is what the many questions are for. Mamba's four bring back four different ones, the denoiser's sixteen between 7 and 8, the motor's 128 between 69 and 84 (its best memory for each question, counted even where "nothing" won).
- *Made more exact by Codex* ([FOCUS.md](../20261226_query_speed/FOCUS.md)): "only the best one" is here a choice made 50 times sharper, not a strict one. And for Mamba it isn't free, as the average says: when a life's first paid waking comes, taking only the best memory costs 0.26 nats [0.18, 0.35] (336 of them), because the best match is then often a paid waking of an *earlier* life.
  A blend protects it from one convincing memory out of place.

**Depth: does an answer shape the next question?** The denoiser and the motor ask four times over. "Chain cut": every question is formed before any answer is heard, then all the answers are given.

| | Chain cut | Without round 1 | 2 | 3 | 4 |
|---|---:|---:|---:|---:|---:|
| Denoiser, Craftax: % more error out of view | **+113** [69, 170] | 2,116 | 1,526 | 432 | 4 |
| ... places that changed | **+26** [8, 63] | 735 | 268 | 270 | 8 |
| Denoiser, mazes: out of view | **+12** [7, 17] | 7 | 72 | 95 | 64 |
| Motor, Craftax: points, old memories | 0 | 1 | 0 | 0 | 2 |
| Motor, mazes: things that have paid | −1.5 [−3.0, −0.6] | −1 | 1 | **13** [8, 18] | −1 |

- **The denoiser chains, in both worlds:** what comes back shapes what it asks next. Nothing asked it to.
- **The motor doesn't.** In the mazes, one round of its four does nearly all of its recall.
- **Mamba can't:** it asks once per moment, and its answer enters above the layers that make its next question (Codex: the next questions are identical, whatever the answer). Asking twice within a moment, at two depths, would give it the means.

**The key that they share has hardly been trained.** After 5,000 updates its weights have moved by 2 to 14% of their length, and the likenesses that it gives go with those of the first, untrained key at 0.91 to 1.00, in both worlds. Put the first key back, and nobody loses anything measurable, but for 3% [1, 8] on Craftax's changed places. So the three askers don't share a
compromise that they have negotiated: they share the codes themselves, centred and scaled.

## Another fifth, the mazes: is time all it needs?

*The night of the 26th. The mazes' agent went on unchanged from update 5,000 to 10,000, two fifths of a training. The marks were written before the run ([PLAN.md](PLAN.md), "Another fifth").*

**By the mark: it grows, and stays below.** Where an old memory is needed, another maze's memories cost the motor **5.5 points [1.8, 8.9]**; it takes 10 to pass. The plan's word for this case: look at the curve together.

| The motor | A tenth | A fifth | Three tenths | Two fifths |
|---|---:|---:|---:|---:|
| **What another maze's memories cost it, where an old memory is needed** (9,591 moments; the mark: 10) | 1.0 [−0.2, 2.1] | 1.9 [−0.2, 4.1] | 2.7 [−0.1, 5.4] | **5.5 [1.8, 8.9]** |
| ... the thing is unseen, and this instruction has already paid here (1,597; 10 mazes) | 1.8 [−2.2, 4.8] | 14.1 [8.9, 20.6] | 23.7 [18.8, 30.0] | **24.7 [17.9, 32.4]** |
| ... unseen, and it never has (10,088; 42 mazes) | 1.5 [0.4, 2.6] | 0.7 [−1.0, 2.4] | 2.0 [−0.8, 4.6] | **4.9 [0.7, 8.9]** |
| **Right,** where an old memory is needed | 41% | 44% | 44% | 49% |
| ... unseen, has paid | 48% | 57% | 67% | 69% |
| ... unseen, never paid | 49% | 51% | 50% | 55% |
| **The same walk under two instructions** (2,617 pairs, both things hidden): right under both | | 5.0% [3.1, 6.9] | 11.0% [6.0, 16.5] | **15.3% [10.1, 20.6]** |
| ... both things have paid (144; 3 mazes) | | 10% | 48% | 61% |
| ... neither has (1,834; 27 mazes) | | 4.1% | 4.5% | 9.4% |
| Codex's 386 pairs: right under both (December's motor: 157) | 5 | 17 | 21 | 35 |

- **What it gained, it gained by recalling.** Over all 21,429 moments of the exam it went from 48.4 to 53.7% right between a fifth and two fifths; on the same moments, with another maze's memories, from 47.0 to 47.8. What its own memories are worth grew in 37 of the 48 mazes. A second draw of instructions on the same mazes says the same: another maze's memories cost 0.2 points [−1.5, 1.8] at a fifth, 5.6 [2.7, 8.4] at two fifths, over all moments.
- **It doesn't know its walks by heart** (`by_heart.py`; what each outcome would mean was written before the readings). Its lessons had improved faster than its exam, 54 to 64% against 48 to 54%, and from update 2,500 on it meets the same walks again. But on 48 large mazes that it learned from, under fresh instructions, it is right 55.2% of the time, and 54.4% on the 48 that it
  never met: 0.8 points apart [−3.3, 4.7]; at a fifth, 47.5 and 47.8%. Another maze's memories cost it about as much in both (6.5 and 5.6 points). What it has learned carries over. Half of its lessons are small mazes, which the exam leaves out; that is probably where the difference comes from (not checked).
- **First what has paid, then what was only seen.** Finding again where an instruction has already led it appeared between a tenth and a fifth, and had nearly all its strength at three tenths. For things that it has only seen, nearly everything happened in the last quarter.
- **For those, it has begun and no more.** Asked for one hidden thing, then for another, neither of which has paid, its commands lean towards the one asked for by 4.2 points [−2.2, 10.3]. What it gained in the last quarter is measurable (5.9 [0.8, 11.5]), the level isn't yet.
- **It now asks with the instruction.** Where it has paid, taking the instruction out of the questions costs 9.3 points [2.5, 20.4] (1.2 at a fifth), the belief 8.6 [4.8, 14.4], where it stood 6.6 [1.6, 11.5], the look 0.2 [−0.5, 1.4]. So it goes back to where this instruction paid. It doesn't picture the thing.
- **It finds better than it acts** (Codex's pairs): one of its questions gives the thing 20 points more of its attention when it is asked for than when another is [9, 32]; at the ages before, 0, 15 and 5. Its commands follow in 35 pairs of 386.
- **For an instant, old memories hold it back** (seen after the readings). When the thing has just come into view, one or two steps ago, it is right 72% of the time, and 89% with nothing to recall. After seven steps the two are level. These are 2% of the moments.
- **Still no chain, and wide questions.** Forming all its questions before any answer costs nothing measurable, as before. They blend 61 to 220 memories. But the blend's sharpness begins to count: four times softer costs 4.2 points [2.0, 6.4] where an old memory is needed, 1.9 [0.8, 3.0] at a fifth.

**The others, in the mazes**

| | A fifth | Two fifths |
|---|---:|---:|
| **Denoiser:** error on places out of view without its memory, times larger (today's agent) | 2.7 (2.5) | 3.5 (3.3) |
| ... if its answers can't shape its next question, % more error out of view | 12 [7, 17] | **34** [23, 48] |
| ... if it may only ask by what is seen (looks, light) | 12 [7, 17] | **39** [28, 51] |
| ... if it takes only the best memory | 11 [7, 15] | 22 [16, 28] |
| **Mamba:** what another maze's past costs its forecast of the next reward, thousandths of a nat | 0.1 [0.0, 0.3] | 0.0 [−0.1, 0.2] |
| **The key:** the motor's loss where an old memory is needed, with the first, untrained key put back, in points | 0.0 [−0.9, 0.8] | 1.8 [0.3, 3.3] |

- **The denoiser relies more on its memory, on chaining, and on fields that aren't seen.** A wall that left it only sensory fields would cost three times what it did.
- **Mamba** still has nothing to remember in the mazes, as expected.
- **The askers still live together:** the motor's steps on the shared key don't undo the denoiser's (−4% [−20, 11]). The key's weights begin to count a little for the motor. The only likenesses that they have changed are the belief's (0.88 with those of the untrained key; the other fields 0.99 to 1.00).

**The world, against today's agent at the same age**

| New over today's error | A tenth | A fifth | Three tenths | Two fifths |
|---|---:|---:|---:|---:|
| in view | 1.10 | 0.87 | 1.00 | **1.07** [1.04, 1.09] |
| out of view | 1.04 | 0.90 | 0.91 [0.88, 0.93] | **1.00** [0.97, 1.04] |
| from another angle | 1.04 | 0.91 | 0.93 [0.89, 0.97] | **1.00** [0.96, 1.05] |
| *what being hidden adds, out of view* | 1.02 | 0.91 | 0.88 [0.85, 0.91] | **0.98** [0.94, 1.03] |

- **Claim 1 still holds: nothing is lost.** But the lead of a tenth on hidden places, there at a fifth and at three tenths, is gone at two fifths.
- *One difference between the two from 7,500 on:* today's agent passed its eye's test there, and four fifths of the looks it has learned from since were chosen by its eye. The new agent's eye passed only at 10,000, so it has seen random looks all along. The judge shows both the same random looks. Whether that explains it, this can't say: one checkpoint moves by about as much.

**What this can't tell**

- **Time, or walks met again.** The motor's recall appeared when its walks began to come back under other instructions: none before update 2,500; up to 5,000, 86,000 lessons at a step met before that now calls for another command; in this stretch 351,000 (large mazes; Codex's count and projection, `EXPOSURE.md`). Craftax has no instructions; the same fifth there would show what time does alone.
- **Whether it goes on.** Most of the change at the mark came between the last two checkpoints, and one checkpoint can wobble.

## Is a fifth of a training long enough?

**For the world and Mamba:** to see their memory, yes; to see all of it, no: what they get from it was still growing. **For the motor, no.** In the mazes its recall appeared between a tenth and a fifth for what has paid, and only by two fifths for what it has merely seen. So a recall that is missing at a fifth, as in Craftax, may still come.

## What to decide, together

1. **The motor leaves AP1** (the user, 27 December, and our design: [AGENT.md](../../../saccade/design/AGENT.md), decision 3, item 6). AP1 learns from ordinary play, commands and rewards included, with no expert to copy. The motor was in this test for one question: can three askers share a key while they all learn? They can, and the key hardly needs to be learned. My plan went too far when it called these agents "the next AP1, motor included".
   - *What carries over:* nothing of the motor reaches the world but its gradient on the key, and that gradient undid nobody's learning. So the world and Mamba should do as well without it (expected, not tested).
   - *What it saves:* 0.9 s of the 3.1 that an update takes in Craftax, 1.1 of 4.0 in the mazes (Codex's profile, `20261226_query_speed`). *And it fits:* with the motor inside, the blocks of 256 steps of AP1's second half overflow the 6 GB card in both worlds; without it they take 3.8 GB at most (Codex's trials there).
   - *The same fifth in Craftax,* which I had proposed on the 26th, would show what time does to a motor that grows up with its world. We don't want that arrangement, so I no longer propose it.
2. **The motor, in AW1.** It must learn two things at once, to picture what it wants and to act on what comes back, and each waits for the other. There it will find a finished world, and fewer lessons. Here it had watched 1.3 million frames before it recalled anything, and at 5.1 million it is still short of the mark. So a start that needs no expert is worth looking for. *Lessons in pairs,* as Codex
   proposes (the same walk under two instructions that call for different commands), stay an option for later (the user, 26 December). It is also how the rats were taught whose memory depends on hunger or thirst: one place, two needs, two right choices ([Kennedy & Shapiro 2004](https://pmc.ncbi.nlm.nih.gov/articles/PMC6729595)).
3. **Before any full training, repairs:** store with each moment the command that was given at it; let the averages learn from a block after it has been used; and, for AW1, leave the sleeping moments out of the motor's lessons. And, since nobody needed to train it: could the key simply be fixed?
4. **Then,** the next AP1: the world, Mamba and the eye on one memory.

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
- **The search never turned the sharpness** (above), and I had written that it did.
- **The search broke through its memory limit** at its second half, for having been rehearsed on a tiny set only. It was run again in two halves; nothing measured changed.

## What this can't tell

One seed, a fifth of a training (two in the mazes), and a motor that watches and doesn't play.
