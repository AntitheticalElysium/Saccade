# The recall panel: results

**For:** the user and Codex. 25 December 2026. Phase 1 of [the programme](../20261225_way_of_asking/PLAN.md): *what can bring back what?* Nothing was trained.

The [plan](PLAN.md) holds seven claims, each with the mark at which it falls. It was committed (026a6ac0) before the judged worlds were read, once: 144 Craftax worlds (21,508 questions) and 240 mazes (26,152). All tables: [readings.txt](readings.txt). The worlds where choices were made, and the attacks: [monitor.txt](monitor.txt). Intervals are 95%, over whole worlds.

## In short

1. **Our agents hold two kinds of recall.** What they see and where they are lead back to the same *event*. The belief leads back to the same *kind* of moment, and another world's past does it nearly as well.
2. **What the belief recalls, it already knew,** at least about rewards within 8 steps, the one thing measured. Read directly, without any memory, it tells them better than what it brings back does.
3. **An event wants one memory, a kind wants many.** Blending helps the second and drowns the first.
4. **What the agent is after decides which parts of the present should count.** No single mix serves everything, and that is partly the worlds' doing.
5. **The look holds the thing, but likeness compares the picture.** The agent's own returns, without a label, can teach a better comparison. In Craftax the remedy is mostly in how we ask, not in what we write. In the mazes the obstacle is the standpoint, and that stays open.

All seven claims stand at their marks ([table](#the-seven-claims-at-their-marks)). One stands more narrowly than I first put it: that what sight brings back belongs to *this* world alone is shown in the mazes only (section 2).

## 1. Which part leads back to the event?

At a moment of its present, the agent asks its past with one part of that moment. How often is the recalled moment a true return, one that had at least half of the same things in view? Only another visit counts: at least 64 steps ago, the agent having been out of sight of here in between. Only moments with a true return to find are counted (56% in Craftax, 81% in the mazes).

| Asked with | Craftax | Mazes |
|---|---:|---:|
| Nothing (chance) | 4% | 4% |
| The command | 5 | 5 |
| What is felt | 12 [11, 13] | 6 [6, 7] |
| **The belief** | **12** [11, 13] | **21** [19, 22] |
| What Mamba carries (98,304 numbers, projected) | 14 [13, 16] | 24 [22, 25] |
| A rough place (error: 4 units, 30 degrees) | 35 [35, 36] | 19 [18, 19] |
| **Sight,** plain likeness of looks | **47** [45, 48] | **42** [41, 44] |
| Sight squeezed into as few numbers as the belief has | 40 [38, 42] | 40 [38, 41] |
| Sight, through a learned view (section 4) | 65 [64, 67] | 45 [43, 46] |
| **Learned view + rough place** | **77** [76, 78] | **48** [47, 49] |
| The exact place | 98 [98, 98] | 57 [56, 59] |
| *The true names of what is seen, compared in the same way* | 87 [86, 88] | *not recorded* |

The belief isn't blind to events (3 and 5 times chance), but it finds a quarter to a half of what sight does. Why?
- **Not recency:** moments of the same ages as those it recalls hit 5% of the time.
- **Not its size:** sight in 256 random numbers keeps most of its power.
- **Not only its narrow output, nor plain likeness:** what Mamba carries does little better, and the best linear view of the belief gives 12% and 22%.
- **Not the looks:** with random ones in place of the agents' own eyes, nothing changes.

**In the mazes everything depends on the standpoint.** If a true return was within 1 m and 15 degrees, sight finds one 78% of the time; up to 2 m and 30 degrees, 28%; beyond, 8%.

**The weak point of this table:** an event is defined here by what was in view, so sight starts with an advantage. The next test doesn't use that definition.

## 2. The same moment, or the same kind of moment?

Something good (a reward) or bad (harm, death) is about to come within 8 steps, or not. Does what memory brings back tell? And if we ask *another* world's past, where nothing can be the same moment? 0.5 is no telling, 1 is perfect. Intervals are ±0.01 to 0.02.

| What tells | Mazes, good: this past / another's | Craftax, good | Craftax, bad |
|---|---|---|---|
| Recalled by sight | **0.68** / 0.55 | 0.52 / 0.52 | 0.50 / 0.51 |
| Recalled by what is felt | 0.53 / 0.51 | 0.60 / 0.59 | 0.52 / 0.52 |
| Recalled by the belief | 0.90 / **0.88** | 0.62 / **0.60** | 0.60 / **0.60** |
| The same before training | 0.53 / 0.51 | 0.59 / 0.58 | 0.52 / 0.52 |
| **The belief itself, no memory** | **0.99** | **0.81** | *not read* |

- **The belief brings back a kind, not a moment.** Another world's past does nearly as well, everywhere.
- **And it already knew.** Read directly, it tells more than the moment it recalls, or a blend of many (0.95 and 0.69).
- **Training made it so,** in the mazes and for danger in Craftax. Not for rewards in Craftax: the status rows on the screen give that to any network.
- **Sight brings back this very maze:** things stay where they were, and pay again. In Craftax it foretells nothing from any past: a reward is paid once a life, and dangers move. There, "sight finds the event" rests on section 1 alone.

**This fits what the trained reader Codex built on 21 December did.** Taking earlier lives away cost it 0.0042 nats per step; shuffling which outcome went with which moment, only 0.0005 ([20261221_phase5](../20261221_phase5/RESULTS.md)). It had learned what kind of world it was in. A likely reason, not a proven one: we let it ask only with its own state, and that state indexes kinds.

**In the brain,** the hippocampus has two main entrances: the content of an experience, and its place ([Knierim et al. 2014](https://pmc.ncbi.nlm.nih.gov/articles/PMC3866456)). Slowly learning what experiences have in common is thought to belong to the cortex, quickly learning single ones to the hippocampus ([McClelland et al. 1995](https://doi.org/10.1037/0033-295X.102.3.419); [Kumaran et al. 2016](https://doi.org/10.1016/j.tics.2016.05.004)). Our belief behaves like the first, our store asked with sight and place like the second. The comparison is mine; the panel doesn't test it.

## 3. One memory, or many?

The same cue recalls its best moment, or an average of its past in which the more alike count more.

| | Craftax: the best one | a few | nearly all | Mazes: the best one | a few | nearly all |
|---|---:|---:|---:|---:|---:|---:|
| Asked with the belief: is something good coming? | 0.62 | **0.68** | 0.65 | 0.90 | **0.95** | 0.95 |
| Asked with sight and a rough place: how much of what comes back is the event? | **77%** | 75% | 44% | **48%** | 47% | 25% |

So how sharply to recall can't be one setting for everything. It belongs to the question.

There is often more than one event to find: several past visits fit in 36% of the questions (Craftax) and 61% (mazes), and where the agent went next differs between them about as much as between any two moments. Their average is a memory of none.

## 4. The look holds the thing, but likeness compares the picture

*(Craftax, where the simulator names what each cell shows.)*

| How sights are compared | Same event found | When every true return was in another light |
|---|---:|---:|
| Plain likeness of looks | 47% | 9% |
| **Through a view learned from the agent's own returns:** same spot, two visits, no label | **65%** | **44%** |
| By the names read from the looks | 69% | 44% |
| By the true names | 87% | 80% |

- **The look has not lost the thing.** What a cell shows can be read from it 95% of the time by day and at dusk, 69% in the dark. Plain likeness gives too much weight to the light.
- **The learned view does nearly as well as reading the names.** What still separates both from the true names is mostly the dark: by day, with a true return in the same light, reading the names finds 86% against 91%; in the dark, 63% against 92%.
- **In the mazes it hardly helps** (+2.4 points): the obstacle there is the standpoint. Whether a better comparison could overcome it, this panel can't say.
- **In the brain,** tolerance is learned from experience alone: views that follow each other in time come to mean the same thing ([Li & DiCarlo 2008](https://pmc.ncbi.nlm.nih.gov/articles/PMC3307055)). Cells of the human temporal lobe answer to one person or landmark across very different pictures ([Quian Quiroga et al. 2005](https://doi.org/10.1038/nature03687)).

## 5. What the agent is after decides which parts count

For each thing the agent may want back, how close to the present is the recalled moment in that respect? 50 is a memory at random, 100 none closer. (Something good to come: as in section 2.) The weights were fitted on the monitor worlds.

| Wanted | Craftax: all parts alike | one mix for all | its own mix | Mazes: all alike | one mix for all | its own mix | It leans on |
|---|---:|---:|---:|---:|---:|---:|---|
| The same things | 72 | 76 | **84** | 72 | 68 | **78** | place, sight |
| The same place | 89 | 92 | **96** | 83 | 76 | **88** | place, sight |
| The same state | 76 | 82 | **90** | 63 | 72 | **80** | what is felt |
| The same hidden past | 69 | 75 | **85** | 50 | 59 | **75** | how recent; in Craftax also what is felt |
| Something good to come | 0.60 | 0.61 | 0.62 | 0.76 | 0.88 | **0.90** | the belief, what Mamba carries |

- **Is it only that our codes can't find the one moment that would serve everything?** Partly not. With the truth in hand, the best single moment for the first four wants together still loses 4 to 7 points (Craftax) and 7 to 10 (mazes) to the best moment for each. A moment rarely comes back whole.
- **Adding every part with the same weight does harm:** 11 and 3 points worse than sight alone at finding the event.
- **The right parts add up:** a rough place beside sight adds 12 points in Craftax, 3 in the mazes. Beside the exact place, sight adds nothing.
- **In people** too, what one is after limits which cues count ([Morcom & Rugg 2012](https://pmc.ncbi.nlm.nih.gov/articles/PMC3516616)).
- **Part of this is by construction:** that sight finds things and feelings find states is no surprise. What isn't given in advance is the price of one mix for all.

## 6. Three facts on the side

- **A match says how far to trust it.** How alike the best match is tells a familiar moment from a new one: a rough place 0.95 and 0.85, sight 0.78 and 0.78 through the learned view (0.73 and 0.75 without), the belief 0.63 and 0.64 (0.5: no telling). How much it stands out tells a right recall from a wrong one: sight 0.79 and 0.63; the belief 0.43 and 0.63.
- **An event can be followed forward for some 8 to 16 steps.** Found by sight, 8 steps after both moments the two are still close in place (closeness 77 and 79); after 32, 64 and 61. What the belief recalls starts at 58 and 63.
- **Different parts lead to the same past visit** far more often than by chance: sight and the exact place 29% and 45% of the time (chance 3% and 7%). This is close to the test used in people ([Horner et al. 2015](https://pmc.ncbi.nlm.nih.gov/articles/PMC4506995/)). In our store the binding itself is given, since the parts of a moment are one row. What varies is which part can find the row.

## The seven claims at their marks

| Claim | Falls if | Craftax | Mazes |
|---|---|---|---|
| **A.** Outside leads to which moment, inside to what kind | the belief finds the event within 10 points of sight; | 35 points apart | 22 points apart |
| | another world's past gives less than half of what the belief brings back | 89% | 96% |
| **B.** What the belief recalls, it already knew | what is recalled tells as much as the belief itself | 0.81 against 0.62 | 0.99 against 0.90 |
| **C.** Kinds want many, events want one | a blend doesn't beat the best one by 0.02 for the belief | +0.070 | +0.052 |
| **D.** The look holds the thing | the learned view gains less than 10 points | +18.5 | *(Craftax only)* |
| **E.** No single mix serves everything | the one mix comes within 2 points of the others | 4 to 9 points behind; none for something good | 9 to 16 behind |
| **F.** The right parts add up | sight and a rough place don't beat the better one | +11.6 | +3.3 |
| **G.** A match says how far to trust it | sight tells familiar from new under 0.7 | 0.78 | 0.78 |

## The predictions I wrote first

| Prediction | Outcome |
|---|---|
| Sight finds the same things in Craftax, less often in the mazes | **Half right.** 47% and 42%: hardly less often, but only in the same light in the one, from the same standpoint in the other |
| The belief alone brings back state and hidden past, but hardly more than moments of the same age; a linear view helps | **Mostly wrong.** It beats moments of its age on the state (75 against 58, 69 against 55), and on the hidden past in Craftax (68 against 58) but not in the mazes (54 against 60). In Craftax the *newest* moment does better still on both (77, 80). A linear view doesn't help it |
| It is weak on things and place | **Right** |
| Training adds little to sight as a cue, something to the belief | **Right for plain sight** (47 and 42% before and after). Through the learned view training adds 8 points in Craftax. The belief finds more events once trained in the mazes (7 to 21%), but **fewer in Craftax** (18 to 12%) |
| With the place known exactly, nothing adds to it; known roughly, sight and place beat both | **Right** |
| For state and what followed, another world's past does nearly as well | **Right for what followed,** by the belief. Wrong for the state: 22 points less in Craftax, 5 in the mazes |
| The strength of a match tells true from false for sight, less for the belief | **Right in Craftax,** no difference in the mazes |

## What this changes in the programme

**A problem with my own phases 2 to 6.** I had planned each as a small training that compares a few forms. That is what our rule on half-truths warns against: when a small training fails it says nothing, and when it succeeds it chooses nothing. The panel now answers much of them with facts.

| Phase | What the panel says | What I would do |
|---|---|---|
| **2. The cue:** chosen parts, or the whole state? | Neither. All parts must be there, and each question must weigh them. The belief alone can't ask for an event. Looks need a learned comparison | Decide it by design |
| **3. Whether to recall** | A match says how far to trust it, and none of our readers is told. For what the belief already knows, recall adds nothing | Tell the readers |
| **4. One, several or the gist** | Both are needed, and the difference is how sharply one asks | Let the question decide |
| **5. Who hears it** | Even a perfect single recall would cost each want 4 to 10 points | Open: only the real system can tell |
| **6. And then?** | An event stays a guide for 8 to 16 steps | Open: across moments first |

**A hypothesis, since found wrong** (the user doubted it, and [the second panel](../20261225_one_recall/RESULTS.md) agrees: every direction has its asker)**: ask with the outside, bring back the inside.** What is seen and where find the event. What comes back is what the agent then believed, and what followed. Kinds are left to the weights, which know them already.

**What must come before any training:** what does the belief lack that memory has? For rewards, little: in the mazes it tells them almost perfectly, and in Craftax its forecast showed no gap that grows with age ([20261220_reward_memory](../20261220_reward_memory/RESULTS.md)). For places out of sight, a lot: the world and the motor already live on it.

## What this can't say

- **What a trained reader could do.** Plain likeness and linear views are a floor. (So is what Mamba carries: seen through a fitted view it finds the event 20% and 33% of the time, and more with more of its numbers.)
- **That a belief can't hold events.** Ours was never asked to. [Lu, Hasson & Norman's model](https://pmc.ncbi.nlm.nih.gov/articles/PMC9000961) recalls by the likeness of its whole inner state, on tasks where that state is what matters.
- **What the agent would gain** by recalling better.
- **Anything beyond one training run per world,** and two worlds.

## Mistakes caught on the way

- The programme's first version cued memory with exact copies of itself: always right, meaningless.
- My first place code called a spot 24 cells away more alike than the next one.
- I gave the agents random looks, though both had learned to use their eyes.
- I fitted the mixes on one measure and judged them on another.
- "Without a label" wasn't true at first: the pairs had been filtered with the simulator's word.
- I had the belief blind to familiarity. That was my scale.
- **After the judged worlds were read:** the plan's marks count "points", which let rich worlds leak in: even a memory at random scored +5. On the monitor worlds this made me believe that sight brings back this world's own events in Craftax too. The measure of section 2 compares moments of one world only. The marks hold under both. Asking eight other worlds instead of one changes nothing (belief 0.87 and 0.59, sight 0.55 and 0.51, mazes then Craftax, monitor worlds).

## Files

`gather.py` puts two worlds into one form; `panel.py` asks and judges; `report.py` prints the tables; `test_panel.py`, 16 trials of the instrument on made-up worlds; `donors.py`, the check with eight other worlds; `run.sh` runs them. The pasts (up to 2.8 GB each) are deleted; the panels are in `~/.cache/saccade_runs/20261225_recall_panel`.
