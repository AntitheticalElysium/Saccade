# One memory, asked one way, by a whole agent: the readings

**For:** the user and Codex. Read on 26 December 2026 against the marks that [PLAN.md](PLAN.md) set before the run. **Readings, not verdicts:** what they mean for the design is to be decided together.
All tables come from what the judges saved, by `results.py`: [Craftax](readings-craftax.md).

**Where it stands:** Craftax is trained and read at a fifth of a training. The mazes are training. Still to come: both worlds at a tenth, the search for better weights, and Mamba with some of its organs blanked.

## The test in one place

One agent per world, grown from nothing for a fifth of a training (5,000 updates, 5.1 million frames). It has **one memory with one key**, and three askers put their questions through **one formula**:

> score of a memory = sharpness × (share of each field × its likeness, added up) − recency × log(age)

| Asker | What it asks | What it gets back |
|---|---|---|
| **Denoiser** | 4 questions for each spot, among the sightings of that spot | its own notes on that spot |
| **Mamba** | 4 questions at each moment, over all earlier moments of its world | a view of the whole moment |
| **Motor** | 32 questions, four times over, over everything seen | the look, the moment, where it is from here |

Each sets, at every moment, what its question holds, how much each field counts, how sharp and how recent. Nothing is assigned to anyone. The eye asks nothing (agreed). *Today's agent* is AP1.5 or December's maze agent **at the same age**: same games, same looks, same noise, same first weights, but a key and a way of
asking for each reader.

## The claims against their marks

| Claim | It falls if | Craftax, after a fifth | Mazes |
|---|---|---|---|
| **1. Nothing is lost** | the world's error is over 5% above today's at both checkpoints, on places long out of view, or on places that changed and were seen since | out of view: **12% less** error [8, 17]; changed: **11% less** [2, 20]; last seen in an earlier life: 8% more [−6, +24], **undecided** | training |
| **2. It learns to ask** | a search finds more than 3 points; or, where an old memory is needed, another world's memories cost the motor nothing measurable (mazes: less than 10 points) | they cost 1.8 points [0.0, 3.7]; awake, 3.6 [1.9, 5.6]. **The letter of the mark holds, its point doesn't:** what is older than 64 steps changes nothing measurable, 0.5 [−0.3, +1.3]. The search: to come | training |
| **3. A new organ joins by itself** | what came and what surprised are ignored though they would help; or the broken organ matters | the broken one: **dropped by all three**. The good ones: the motor ignores them; Mamba, and whether they would help: to come | training |
| **4. The askers can share one key** | an asker's steps undo, on average, more than a tenth of what another's own steps gain | none does. The motor's steps *help* the denoiser if anything: −6% undone [−15, +2]; for Mamba −7%, poorly known [−30, +21] | training |
| **5. Mamba learns the rules of its world** (Craftax) | late in a world, its forecast of the next reward is worse than today's; or another world's past costs it nothing measurable | better than today's by 3.0 thousandths of a nat [1.9, 4.1]; another world's past costs 2.0 [1.0, 3.2]. **Both halves hold, for one matter only: sleep.** Mamba has learned to ask how nights go in this world, and whether waking has already paid; hardly anything yet on how hard this world hits | no claim |

Intervals: 95%, whole worlds drawn again. They say how much a reading would move with other worlds, **not with another training**: the ratio of the two agents' training losses moves by about 6% from one reading to the next, so a single checkpoint can flatter or wrong either of them. That is why claim 1 asks for two.

## Claim 1, Craftax: nothing lost so far, one kind of place undecided

| Places | New / today's error | Without its memory, the error is ... times larger: new | today's |
|---|---:|---:|---:|
| out of view, unchanged | 0.88 [0.83, 0.92] | 31 | 30 |
| changed, and seen since | 0.89 [0.80, 0.98] | 16 | 13 |
| last seen in an earlier life | 1.08 [0.94, 1.24] | 7 | 8 |
| in view | 0.92 [0.91, 0.93] | 1.2 | 1.3 |

- **The main risk of the plan didn't show.** "Take the newest" was built into today's agent and had to be learned here. Where things changed and an old sighting misleads, the new agent makes 11% less error, not more.
- **Earlier lives:** the 8% comes from a few worlds. World by world the ratio is 1.03 [0.93, 1.14], and slightly fewer places are off than with today's agent (error over 0.002: 17.7% of them, against 18.7%), but the worst are a little more frequent (over 0.05: 0.43%, against 0.31%). The reading at a tenth will
  add a second look.
- **Part of the lead isn't memory.** Without any memory the new agent's error is also 8 to 13% lower, except where things changed. So "12% less" isn't owed to how it asks. What can be said is that asking in the general way gives it as much as the special reader gives today's.

## Claim 2, Craftax: the motor uses the last minute, not what is older

How often the motor does what is best, and what it loses (points) when something is taken from it; moments awake only, see [below](#mistakes-of-mine):

| | An old memory is needed (1,452 moments) | Recent will do (5,762) |
|---|---:|---:|
| as it is | 34.8% [32.1, 38.0] | 64.3% [62.7, 65.8] |
| with another world's memories | −3.6 [−5.6, −1.9] | −4.4 [−5.2, −3.5] |
| with nothing to ask | −2.8 [−5.1, −0.7] | −5.8 [−6.8, −4.8] |
| **with its last 64 steps only** | **−0.3 [−1.4, +0.8]** | +0.2 [−0.3, +0.6] |

- **What it recalls does matter, and all of it is recent.** Another world's memories also take away its own last minute; that is what costs.
- **There was something to use.** The expert it watches would lose 0.6 nats per moment without what is older than 64 steps (at most: a policy that has just been reset is also a little lost). The motor's gain from it is 0.02. In 40% of these moments, the expert who remembers and the one who forgets both walk, but in different directions.
- **It leans on what it did and where it stood:** its last commands (6% of its questions at the start, 16% now), its motion, the spots where it stood (10 to 14%).
- **It repeats itself too much** (seen after the readings): it gives its last command again in 34% of the moments that need an old memory, where that would be best in 21%, and in 40% of the others, where it would be best in 28%. When the best is to walk another way than a moment ago, it keeps going 6 times out of 10. Its memory
  adds a little to this: with nothing to recall it repeats 5 points less. Part of it is to be expected: whoever knows less than its model exaggerates what is frequent.
- **Rival explanations, not told apart yet:**
  1. It could ask better but hasn't learned to (the search, later today).
  2. A fifth of a training of watching is too short for it: it is still improving (right on 47% of its lessons at half-way, 50% at the end).
  3. Mamba's belief already brings it what it needs.
  4. **Watching gives little reason to look back.** Once someone is on the way, their last command tells the next one; an old memory matters only when they turn. This trap is known: [Wen et al. 2020](https://arxiv.org/abs/2010.14876) call it the copycat problem (its mark: the learner's commands follow from the last ones more
     than the expert's do). [T4CT, November 2026](https://arxiv.org/abs/2611.40505) shows what it does to memory: in a simulated robot arm trained by watching, the colour to remember could be read in what memory returned 97% of the time, but the arm took that colour 39% of the time (chance: 20%), and followed a swapped memory 16% of the time. A second way out, trained
     to choose from the present view and the memory alone, brought this to 96 and 95%. (Part of their leak, the noised action that their arm is trained on, doesn't exist here. Read: the first in its sections 1 to 5, the second without its appendix.)

## Claim 3, Craftax: the broken organ is dropped; the good ones aren't used by the motor

What each asker's questions lean on, in % (the starts were drawn at random):

| | look | sharp look | light | motion | command | display | belief | what came | what surprised | **broken** | where, stood |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Denoiser: start | 11 | 9 | 12 | 9 | 7 | 7 | 7 | 11 | 12 | **16** | |
| after a fifth | **40** | **17** | 10 | 6 | 5 | 3 | 4 | 7 | 5 | **3** | |
| Mamba: start | | | 7 | 16 | 10 | 9 | 12 | 5 | 19 | **23** | |
| after a fifth | | | 6 | 17 | 8 | 12 | **21** | 6 | 21 | **10** | |
| Motor: start | 10 | 9 | 7 | 7 | 6 | 9 | 8 | 8 | 6 | **8** | 19 |
| after a fifth | 8 | 10 | 5 | 8 | **16** | 6 | 7 | 6 | 4 | **3** | 26 |

- **The broken organ:** all three turned it down by themselves, in 2,500 updates. For the motor, blanking it changes nothing (0.0 points [−0.2, +0.3]).
- **What came, what surprised:** blanking them costs the motor nothing either. For Mamba, `blank.py` will tell, later today. (A share alone proves nothing: a question may give weight to a field that it leaves empty.)
- **The user's split between two kinds of evidence is appearing by itself.** The denoiser went from 20 to 57% on the look and the sharp look. Mamba went from 45 to 60% on belief, display, outcomes and surprise. The motor uses both. One part of the prediction isn't there: the denoiser hasn't turned to the light (12 to 10%).

## Claim 4, Craftax: they live together

- **The motor's steps on the shared key don't undo the denoiser's gains,** and nobody undoes the motor's (0%).
- *What this reading leaves out:* the motor pulls 17 times harder on the key than the denoiser does. The optimizer divides each step by the whole pull, so the denoiser's own steps are smaller than they would be alone. That would show as a loss in claim 1.

## Claim 5, Craftax: it has learned to ask about sleep, and about nothing else yet

| Next reward, thousandths of a nat | Early in a world | Late |
|---|---:|---:|
| its loss (today's agent's) | 176.8 (181.2) | 170.9 (173.9) |
| asking another world's past costs | 1.3 [0.7, 2.0] | 2.0 [1.0, 3.2] |
| asking nothing costs | 1.5 [0.8, 2.3] | 2.3 [1.1, 3.7] |

- **What memory gives grows with the world's age,** from 1.3 before step 256 to about 2.4 after step 1,024: what learning the world's rules should look like. Another world's past cost today's agent 0.1, at the end of its training.
- **Being better than today's agent proves nothing about memory:** the lead is already there in the first 64 steps of a world, when there is no past to ask, and it doesn't grow.

**What it remembers** (seen after the readings, from the same saved forecasts): 1.8 of the 2.0 are lost while the player sleeps. Beside something that hits, at work or on the way, another world's past costs next to nothing. Asleep, two things come apart:

- **An event: "have I been paid for this already?"** Waking up is rewarded once in a life. When it is, another world's past costs **1.03 nats** [0.80, 1.30] if that world's player had already been paid in its present life, and 0.13 [0.00, 0.27] if it hadn't.
- **A rule: how fast one tires here,** learned over the nights. In a life's first sleep, what asking nothing costs, in thousandths of a nat per step:

| One tires every | no earlier life has woken in this world | 1 or 2 have | 3 or more |
|---|---:|---:|---:|
| 10 steps | 8 [3, 29] | 66 [28, 135] | **125** [70, 180] |
| 20 steps | 7 [0, 14] | 16 [2, 33] | 17 [6, 33] |
| 30 steps, as usual | −1 [−4, 1] | −1 [−4, 3] | −2 [−7, 3] |
| 45 steps | −2 [−8, 5] | 0 [−8, 9] | 14 [4, 21] |
| 60 steps | 19 [7, 38] | 14 [−5, 38] | 21 [8, 34] |

  Where the world is as usual, its past adds nothing to what Mamba knows anyway, however long it has lived there. Where one tires three times faster, its past is worth more with each night lived there. *Caution:* these are 14 worlds, and half of them make most of the total; and an agent meets an empty memory only when a world begins, so "asking
  nothing" is a strange state for it. Another world's past gives the same picture there (−13, 25, 95), less clearly elsewhere, where the event above weighs in too.
- **Hardly learned: how hard zombies hit and how fast one heals.** Another world's past costs less than 0.02 nats when health is lost or regained. Hunger and thirst don't show in rewards. On finished agents, December's memories got more out of a world's past: the sum of surprises saved 5 to 6 (all rewards together), and Codex's read of past outcomes
  made two thirds of its gain on damage (`20261221_memory_readings`). Here, Mamba has had what came and what surprised for 2,500 updates only.

## Is a fifth of a training long enough?

For the world's memory, yes: without it, the error on places out of view is 31 times larger. For the motor's, it can't be told yet: it is still learning, and this is the question to settle before going on.

## Mistakes of mine

- **Sleep.** While the player sleeps, Craftax ignores its commands, so what the expert would "rather do" means nothing. I had not left those moments out: they are 19% of the lessons that the motor was given in training, and 40% of the held-out moments that I had counted as needing an old memory. Awake, 20% of the moments need one, not 25%. Both
  readings are in the tables; they agree.
- **The mark of claim 2 was too weak for Craftax.** Another world's memories take away the last minute along with the rest. What tells whether *old* memories are used is the row "last 64 steps only", which was in the exam but not in the mark.

## What this can't tell

One seed, one checkpoint so far, a fifth of a training, and a motor that watches and doesn't play.
