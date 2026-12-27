# A learned sense of place: what the literature says, and five checks

**For:** the user and Codex. 27 December 2026. The question and the predictions are in [PLAN.md](PLAN.md), written before the results. Nothing was trained; the graphics card was left to Codex.
**The design that came out of it: [PLACE.md](../../../saccade/design/PLACE.md).**

*Corrected the same evening.* The user agreed to the idea, and objected to three things I had written: that the head should hold a few explicit guesses, that the reader should follow a rule (the visit just recognised comes first), and that the map would only ever be the memories. A second round of reading supports the user on all three.
The sections below say so where it matters, and check 4 is new.
*Then the user asked why the head should need a network of its own, and why it should ask only now and then.* Check 5 and the section after it answer that.

**The user's idea.** Saccade keeps a running belief of where it is, with its doubt. A small head refines it at every step from sensed movement, what it sees, Mamba's belief and what the shared memory brings back. Old memories are never corrected; new ones are just added. Could this grow from the
losses we have, without a graph of positions or an explicit loop closure? Is it closer to the brain? What is missing?

## The answer in short

1. **The idea is better than what I proposed this afternoon** (positions worked out again from links), and it needs no graph. Correcting only the present brings about nine tenths of what fitting every position again would bring, in having a right memory within reach (simulated walks, with an ideal head).
2. **Our loss holds the lesson.** For today's maze agent, being off by 25 cm already makes the error of the next picture 2.2 times larger (the sky left out); losing every old memory, 1.5 times. Up to about a metre and 40 degrees, a step towards the right place nearly always helps. Further off there is no slope left, but the right place still foresees better than a
   wrong one in nearly every frame. So a head can learn small corrections by sliding, and finding itself again by *choosing* among the places its memories offer.
3. **It won't grow by itself in the agents we have.** They are handed the exact place, so Mamba holds hardly any sense of place, and the world trusts places blindly. The motion must drift in training.
4. **It is much closer to the brain:** close to the leading model of the hippocampus. The brain, though, is born with its compass.
5. **Missing from the idea as stated:** a compass, given; a reason to learn it; and care not to take its own recent memories for evidence. I had also asked for several explicit guesses, and for a rule about which memories come first. Neither is needed: a learned state can hold several guesses, and a preference can be learned.
6. **It has been done in pieces, never whole:** I found no model that has the doubt, its own memories as evidence, prediction as the only teacher, and real drift. Good for a publication, and the main risk.
7. **A map can grow in the head itself, within one life.** It has in other networks, and brains have both kinds: memories at once, and a slower map outside them. It takes a reason, and our memory may be the easier route.

## Has anyone done this?

The idea has a family. All of them keep a running sense of place, move it by sensed movement, and learn from prediction. What differs is what corrects it, and whether real drift was ever put in.

| | What it learns from | What corrects the place | Was drift tested? | Are old memories moved? |
|---|---|---|---|---|
| [GTM-SM, 2018](https://arxiv.org/abs/1804.09401) | the next pictures | movement only. **Its appendix D is this very idea:** the picture asks the memory for places that looked alike, a small network merges them with the moved place, doubt included | only obstacles that stop a step, in a toy picture | no |
| [DVBF-LM, 2019](https://arxiv.org/abs/1805.07206) | the next readings of a laser or a camera (its model of movement was taught beforehand, on another maze) | the picture, through a learned map; the place is held as 50 to 1,000 guesses, because it "is highly non-Gaussian and has several maxima" | **yes:** after 3,000 steps the error is 0.03 instead of 0.14 | the map is a separate thing that goes on being fitted |
| [the same group, 2021](https://arxiv.org/abs/2006.10178) | the next pictures of a flying drone | the same, with the camera's geometry given | **yes:** drift "does not compound"; under 0.4 m online over flights of 232 m on average | the same |
| [Tolman-Eichenbaum machine, 2020](https://doi.org/10.1016/j.cell.2020.10.024) (a leading model of the hippocampus) | the next observation | the sight asks the memory for "candidate" places, and these "refine the path integrated" one | no: "in the tasks examined in this manuscript there is no uncertainty" | no |
| [Spatial Memory Pipeline, 2020](https://doi.org/10.1101/2020.11.11.378141) (DeepMind) | which visual memory will light up next | visual memories, at one step in ten | not analysed | no |
| [Ventura et al., 2026](https://arxiv.org/abs/2602.03490) | the next token of a made-up scene, given the jump to it | nothing: the jumps are exact | no | – |
| [World SLAM Model, December 2026](https://arxiv.org/abs/2609.32626) (robots) | the next pictures, and **true positions** | the network, with its last frames; earlier estimates "remain fixed once the chunk is complete", and no loop closure is described | yes, and it reaches the goal in 70% of homes against 60% for the best rival | no |
| [AWM-3DFM, September 2026](https://arxiv.org/abs/2609.21502) (robots) | **true positions** and depth | a learned memory, *and* explicit loop closure with a graph | yes: 0.12 m off with loop closure, 0.38 m without | yes |

I found none that has everything at once: a doubt, the memory's own places as evidence, prediction as the only teacher, and real drift. That would be new. It is also the risk.

**What emerges, in these and other networks.**

- A sense of place, and cells like the brain's (for places, borders and directions), from prediction alone (Spatial Memory Pipeline; the Tolman-Eichenbaum machine; [Recanatesi 2021](https://doi.org/10.1038/s41467-021-21696-1); [Gornet & Thomson 2024](https://arxiv.org/abs/2308.10913)). Ventura's network answered 99.2% of questions about pairs of places it had never been shown together, which takes a map and not a list of transitions.
- **But not always.** In [Levenstein et al.](https://doi.org/10.1101/2024.04.28.591528), the presence of cells tuned to places "is not sufficient to guarantee a cognitive map". A coherent one formed only when the network was told which way it faced *and* had to predict at least two steps without seeing.
- **And only if asked.** Agents rewarded for finding their way without sight grow maps that are "selective and task dependent" ([Wijmans 2023](https://arxiv.org/abs/2301.13261)). Our Craftax agent, which nobody asks where it is, had none ([November](../20261123_belief_map/RESULTS.md)).
- **A place learned from pictures alone may not be a place.** Networks that teach themselves camera positions by redrawing views learn a code that redraws well and means another position in another scene ([Mitchel 2026](https://arxiv.org/abs/2510.13063)). Two things protect us: the movement is sensed in metres, and the place is settled *before* the picture it has to predict.

## Is it closer to the brain?

**Yes, clearly.** It's close to the leading model of the hippocampus, and each part has its counterpart:

| In the idea | In the brain |
|---|---|
| Moved by sensed movement, corrected by what is seen | Grid cells drift with the distance walked until the animal meets a border, which corrects them ([Hardcastle 2015](https://doi.org/10.1016/j.neuron.2015.03.039)) |
| The present picture asks the memory | The model above; in people, the hippocampus codes the place best when movement and landmarks are both there ([Wei 2025, preprint](https://doi.org/10.1101/2025.05.14.654008)) |
| It learns which evidence to trust | Rats that were always disoriented before entering a room gave its landmark much less control over their compass and place cells: it depends on the "learned perception of the stability of the cues" ([Knierim 1995](https://doi.org/10.1523/JNEUROSCI.15-03-01648.1995)) |
| It carries its doubt | Compass cells vary in a second way besides direction, mostly when cues conflict, and this predicts how fast they realign ([Ajabi 2023](https://doi.org/10.1038/s41586-023-05813-2)). That this is doubt is a theory ([Kutschireiter 2023](https://doi.org/10.1073/pnas.2210622120)). I found no recording that shows doubt about *place* |
| Old memories stay where they were filed | I found no study of an animal re-filing them after it had been lost (this afternoon's search, repeated tonight) |

**Where the brain differs, and what it teaches:**

- **It doesn't start blank.** Compass cells are there before a rat pup opens its eyes ([Tan 2015](https://doi.org/10.1016/j.cub.2014.12.030)), and "a rudimentary map of space is already present" the first time it leaves the nest ([Langston 2010](https://doi.org/10.1126/science.1188210)). Together with Levenstein: give the compass and the geometry, learn the rest.
- **Weighing evidence takes long to learn.** Adults weigh landmarks against their own steps almost perfectly; children of 7 to 8 still switch from one to the other ([Nardini 2008](https://doi.org/10.1016/j.cub.2008.04.021)).
- **It seems to try its guesses in turn, not to average them.** When a familiar room suddenly turns into another, place cells flicker between the two maps, about 8 times a second, then settle ([Jezek 2011](https://doi.org/10.1038/nature10439)).

## 1. Does our loss teach where one is?

**Yes, and loudly: up to about a metre and 40 degrees the way home is always downhill. Further off it only says "wrong".** (`bowl.py`, all figures in [bowl.txt](bowl.txt); the maze agent with one way of asking, at two fifths of a training; 24 held-out mazes, 144 frames.)

How many times larger the error of the next picture gets when the agent is off, relative to its memories older than 64 steps:

| | Whole picture, any frame | The same without the sky | Cells unseen for 65 steps or more | Of two guesses, the right place foresees better | Going half-way back helps |
|---|---:|---:|---:|---:|---:|
| Old memories gone | 1.7 [1.5, 1.9] | 1.5 [1.3, 1.7] | 4.5 [3.8, 5.4] | 94% | – |
| Off by 0.25 m | 4.0 [2.8, 5.3] | 2.2 [1.7, 2.8] | 3.8 [3.1, 4.7] | 96% | 96% |
| Off by 0.5 m | 8.3 [5.7, 11.1] | 3.9 [2.9, 5.2] | 8.7 [6.7, 11.5] | 99% | 100% |
| Off by 1 m | 11.9 [7.9, 16.5] | 6.0 [4.2, 8.3] | 14.3 [10.8, 19.4] | 99% | 90% |
| Off by 2 m | 14.1 [9.8, 19.0] | 7.2 [5.1, 10.1] | 18.4 [14.0, 25.0] | 99% | 65% |
| Off by 4 m | 16.0 [10.1, 23.5] | 7.4 [5.0, 10.6] | 18.0 [14.1, 23.6] | 98% | 47% |
| Off by 8 m | 13.0 [8.6, 18.8] | 6.7 [4.4, 9.8] | 13.5 [10.2, 18.2] | 97% | 27% |
| Off by 2.5° | 1.8 [1.5, 2.0] | 1.4 [1.2, 1.6] | 1.9 [1.7, 2.3] | 94% | 94% |
| Off by 5° | 3.3 [2.6, 4.1] | 2.2 [1.7, 2.8] | 4.4 [3.6, 5.6] | 96% | 97% |
| Off by 10° | 6.9 [5.3, 8.8] | 4.0 [3.0, 5.3] | 10.1 [7.7, 13.4] | 99% | 98% |
| Off by 20° | 12.5 [9.4, 16.0] | 6.7 [4.8, 9.2] | 17.2 [13.0, 23.9] | 99% | 95% |
| Off by 40° | 19.8 [14.5, 25.7] | 9.8 [7.0, 13.3] | 25.0 [19.4, 33.4] | 99% | 85% |
| Off by 80° | 25.5 [17.8, 35.1] | 12.8 [8.9, 17.8] | 27.9 [21.6, 37.0] | 99% | 62% |
| Off by 160° | 19.0 [13.5, 25.9] | 10.7 [7.8, 14.4] | 23.3 [18.2, 30.6] | 99% | 45% |

- **For the picture as a whole, being off by 25 cm costs more than losing every old memory.** The agent grew up with exact places, so it has never learned to doubt one. It listens to its misplaced old memories even about what it has just seen: on surfaces seen within the last 8 steps, the error is 2.3 times larger at 25 cm and 6.1 times at 1 m, and hardly larger without old memories (1.1).
- *The sky:* cells that show some of it are over a third of the picture and take most of the damage at 25 cm, because a wall that lies a little off lands in them. Hence the second column.
- **The slope reaches about 1 m and 40 degrees.** From there, going half-way back helps about nine times in ten. At 2 m and 80 degrees it helps two times in three; beyond, no longer.
- **But the right guess nearly always wins.** Given the right place and a wrong one, the next picture prefers the right one in 94 to 99% of frames, however far off the other is. So a lost agent can't slide home, but it can *choose*, if one of the places in question is the right one.

- **One noise level is enough.** A training step sees each frame at one level only. Starting from nothing but noise, going half-way back helps just as often: 96, 98 and 91% from 25 cm, 50 cm and 1 m; 98 and 94% from 10 and 20 degrees.

**What I had predicted, and got wrong:** that the whole picture would barely notice (a few percent), and that the error would level off near "no old memories". It notices enormously, and levels off far above.

**Is this really what being off means?** `test_bowl.py`: moving the old memories one way gives the same picture as moving the agent, its last frames and its recent memories the other way, and moving everything together changes nothing.

**What it rules out:** that the lesson isn't in our loss. **And what it doesn't show:** that a head learns it. Today's code doesn't even pass it on (below).

## 2. Is it enough to correct the present?

**Mostly yes. And the piece that's missing isn't the graph, it's how the memories are read.** (`drift.py`, all figures in [drift.txt](drift.txt); 95 held-out mazes, 40 rover outings; no network.)

For places last seen 65 steps ago or more, in %:

| | Good robot, mazes | Poor robot, mazes | Good robot, open ground | Poor robot, open ground |
|---|---:|---:|---:|---:|
| **A right memory is within reach** (filed where the agent looks) | | | | |
| never corrected | 80 | 45 | 21 | 4 |
| **present corrected** (the idea) | **93** | **82** | **69** | **62** |
| everything fitted again (the graph) | 95 | 86 | 76 | 67 |
| **The newest one there is right** | | | | |
| exact places | 75 | 75 | 75 | 75 |
| never corrected | 51 | 21 | 7 | 1 |
| **present corrected** | **61** | **44** | **45** | **42** |
| … and memories of the visit just recognised come first | 65 | 52 | 47 | 45 |
| … and the last stretch walked bends along | 64 | 49 | 50 | 46 |
| everything fitted again | 68 | 57 | 54 | 49 |

- **Correcting the present alone brings 87 to 91% of what the full graph brings,** in having a right memory within reach.
- **Against my marks** (3 points behind the graph: none needed; more than 10: adding isn't enough), on "the newest is right": 6.5, 12.5, 9.6 and 7.4 points behind. So it isn't settled for the idea as it stands, and it falls short for the poor robot in the mazes.
- **Why.** What was filed just before a correction stays there as a ghost, and it is newer than the right one. A reader that always trusts the newest is misled.
- **Two cheap remedies, neither of them a graph.** If the memories of the visit just recognised come first, the gap in the mazes shrinks from 6.5 to 2.8 points and from 12.5 to 4.6. If the stretch just walked bends along once, the gap in the open is about halved (9.6 to 4.6; 7.4 to 3.2).
  The first is what recall does in people: what comes back brings its neighbours in time ([Kahana 1996](https://doi.org/10.3758/BF03197276)). It may need no new part: our askers are already told how old a match is, so they could ask for others of that age. As a rule it was only this simulation's stand-in. The design leaves the preference to be learned.
- **A wrong recognition in ten changes little** (0 to 2 points for the idea, 0 to 3 for the graph), as long as the head weighs how far off it is and lets several that agree overrule it. My first head jumped onto every recognition, and did worse than one that never corrects.
- **The graph's own ceiling is far from exact places** too: 7 to 26 points on "the newest is right". About a third of what drift destroys, nobody gets back.

**How solid is this?** The head in this simulation is ideal: it knows how fast its doubt grows. A learned one will do worse. How often the look recognises a place is assumed (the mazes' rule comes from the recall panel; in the open I guessed 3 m and 30 degrees).
With a much stricter rule in the open (1.5 m and 20 degrees, on 12 of the walks) all conditions find less, and correcting the present still brings 90 to 92% of what the graph brings ([strict.txt](strict.txt)). `test_drift.py` holds the simulation against known cases. It caught a real mistake: I had the mazes' camera level, and it looks 5.7 degrees down. The first full run was thrown away; its conclusions were the same.

## 3. Has a sense of place already grown in Mamba?

**No.** (`where.py`, [where.txt](where.txt); the same 24 lives; ridge regression, always read on mazes it wasn't fitted on.) Share of the variance told, 1 being all of it:

| | From Mamba's state | From its last motion alone |
|---|---:|---:|
| The place it was at 1 step ago, from here | 0.88 [0.87, 0.89] | 0.99 [0.99, 0.99] |
| The way it faced 1 step ago | 0.32 [0.30, 0.35] | 0.99 [0.99, 1.00] |
| The place it was at 8 steps ago, from here | 0.50 [0.48, 0.52] | 0.43 [0.41, 0.44] |
| The way it faced 8 steps ago | 0.21 [0.19, 0.24] | 0.18 [0.17, 0.19] |
| The place it was at 32 steps ago, from here | 0.17 [0.15, 0.20] | 0.09 [0.09, 0.10] |
| The way it faced 32 steps ago | 0.01 [0.00, 0.02] | 0.01 [0.00, 0.01] |
| The place it was at 128 steps ago, from here | 0.04 [0.03, 0.05] | 0.03 [0.02, 0.03] |
| The way it faced 128 steps ago | -0.01 [-0.02, -0.01] | -0.00 [-0.01, -0.00] |
| The place where it started, from here | 0.03 [0.01, 0.05] | 0.03 [0.02, 0.03] |
| The way it faced at the start | -0.01 [-0.02, -0.00] | -0.00 [-0.00, 0.00] |

- Mamba is told its own motion at every step, and yet, beyond a few steps, it hardly knows more about where it has been than its last motion alone gives away. It doesn't know where it started or which way it was facing then.
- **It isn't a failure: nobody asks.** The exact place goes straight to the memory's geometry, so knowing it earns Mamba nothing. In November the Craftax agent's belief held none either.
- **So a sense of place won't grow by itself in the agents we have.** It takes the need: an agent that isn't handed its place.
- *Limits:* a linear reading; something stored in another form would escape it. The instrument finds a planted sense of place, and finds nothing where there is none.

## 4. Does what it sees say where it is?

**Yes, but one frame isn't enough.** (`find.py`, [find.txt](find.txt); added after the user's answer, so it isn't in PLAN.md. The agent's own codes, a comparison written by hand, nothing trained. 23 of the same lives, 340 frames of which half had been seen 65 steps ago or more; the first life served to set it up and is left out.)

Each surface in view asks 8,192 older ones, drawn at random, where it has been seen before. The movement that lays the whole view on the answers is worked out in closed form, and the question is asked again from there. How often it ends near the truth, in %:

| It starts | Within 25 cm and 5° | By depth alone | With wrong looks | Within 1 m | By depth alone | With wrong looks |
|---|---:|---:|---:|---:|---:|---:|
| slipped by 0.5 m and 10° | **50** [46, 55] | 39 | 27 | 91 | 94 | 87 |
| slipped by 1 m and 10° | **35** [31, 39] | 18 | 14 | 78 | 66 | 61 |
| slipped by 2 m and 10° | **20** [16, 23] | 4 | 4 | 52 | 30 | 33 |
| slipped by 4 m and 10° | **9** [6, 12] | 1 | 2 | 29 | 10 | 15 |
| lost, with no idea | **31** [26, 36] | 10 | 2 | 50 | 24 | 12 |

- **When it's lost, the look finds the place** (31% against 2% with another surface's looks), and depth alone does part of it (10%). So the place really is in what it sees, and the memory can give it back.
- **One frame is right a third to a half of the time.** The rest has to add up over steps, which is what a state is for.
- *Limits:* the mazes, with exact depth. An untrained comparison is a floor for a learned one.

## 5. How often should it ask, and what must the judge know?

**At every step, and it must know new ground when it sees it.** (`often.py`, [often.txt](often.txt); not in PLAN.md either. The agent's own codes, true walks, a poor robot's drift. A small judge says how far to follow each answer. It was taught on four mazes, from the simulator's truth, and read on twenty others. Each moment is filed where the agent then believes itself to be.)

For surfaces seen 65 steps ago or more: how often the newest such memory lies close to where the agent looks for it.

| | Within 25 cm | Within 50 cm | Trust in an answer, on known / new ground |
|---|---:|---:|---:|
| It never asks | 7% [5, 8] | 24% [21, 28] | – |
| It asks at one step in eight | 20% [18, 23] | 50% [45, 55] | 0.75 / 0.06 |
| **It asks at every step** | **33%** [29, 37] | **62%** [56, 68] | 0.33 / 0.01 |
| At every step, with a judge that also keeps count of its doubt | 13% [9, 16] | 24% [18, 31] | 0.47 / 0.18 |

- **Each step brings new evidence:** 13 points [9, 16] more than one step in eight. The rival, that neighbouring steps repeat the same mistake, is out.
- **The danger is new ground.** There the question still "recognises" something, metres away. The best judge hardly listens there. The one that keeps a doubt, like a Kalman filter, believes more the less sure it is, and counts the same wrong answer again at each step. It ends hardly better than never asking (13 against 7% within 25 cm, the same within 50).
- **So a hand-made filter isn't the safe choice.** What is needed is a judge that remembers what it has already been told, and is taught on whole walks: a recurrent network.
- **Silence comes by itself.** In half of the steps between 65 and 250, less than a quarter of the view had been seen before. The longest such stretch of a life lasts 64 steps (median).
- *Limits:* both judges learned from single answers, so this says nothing against a *learned* doubt. A hand-written question, mazes only, a poor robot only. All of them stay far from exact places.

## Does it need a network of its own?

**Probably not: Mamba can do it.** The design gave the head its own recurrent network because "each of its steps depends on its last answer", which Mamba's pass over a whole stretch can't follow. That was wrong. Its questions can start from the path counted since the beginning of the stretch, known beforehand. The only thing that hangs on the last answer is the place itself, and that is arithmetic on a few numbers.

**For Mamba:**
- **Its cell can count steps.** The state of [Mamba-3](https://arxiv.org/abs/2603.15569), the one we use, is turned at each step by an angle computed from the input, and the angles add up (`angle_dt.py`). [MapFormers](https://arxiv.org/abs/2511.19279) (May 2026) shows what this buys: on returning to places in a small grid world, plain Mamba is right 38% of the time, the same with such turns 84%. A
  network with such turns *and* an attention memory gets 100%.
- **State-space world models already keep their place.** [S4WM](https://arxiv.org/abs/2307.02064), taught only to foresee pictures from commands, watches four rooms for 501 steps and then redraws them for 500 more, with a fifth of the error of a recurrent network or a transformer. [R2I](https://arxiv.org/abs/2403.04253) has no separate memory, and beats people in three of the four sizes
  of Memory Maze after 400 million steps.
- **What breaks them is holding what was where:** with ten rooms and 1,100 steps, S4WM struggles too. In Saccade that is the memory's job.
- **Being lost looks like a changed world.** Only a network that sees both sides can tell which it is.
- **One network can specialise inside.** Networks taught twenty tasks form groups of units for each kind of work ([Yang 2019](https://doi.org/10.1038/s41593-018-0310-2)); networks taught faces and objects split by themselves ([Dobs 2022](https://doi.org/10.1126/sciadv.abl8913)). In rats, the cells that track place also track a sound's pitch when the task asks for it
  ([Aronov 2017](https://doi.org/10.1038/nature21692)), or time and distance on a treadmill ([Kraus 2015](https://doi.org/10.1016/j.neuron.2015.09.031)).

**Against:**
- **DeepMind kept them apart,** with a network for the place beside the one that acts ([Banino 2018](https://doi.org/10.1038/s41586-018-0102-6)), or three for direction, place and borders (the Spatial Memory Pipeline). And the brain has its compass cells before it sees.
- **A trained Mamba may ignore a new read.** In December one opened it and learned no use of it ([20261218_memory_in_belief](../20261218_memory_in_belief/RESULTS.md)).
- **It could lose something else.** When P1.5 got the body's clocks from elsewhere, its belief kept less of them.

**Why the two DeepMind models let sight correct the place at only 5 and 10% of the steps:** their networks had to *learn* to count steps, and constant correction would have spared them that. In Saccade geometry counts the steps. The Tolman-Eichenbaum machine asks its memory at every step, let in gradually, and its place code emerges all the same.

**Does constant access wear down what Mamba keeps by itself?** Partly. Late in a world, cutting the new Craftax agent off from its memory makes its reward forecasts 17% worse (0.097 to 0.113 nats), and they end up worse than AP1.5's without memory (0.106; [Codex](../20261227_ap1_shared/RESULTS.md)). People who rely on GPS lose some of their own sense of the way too
([Dahmani & Bohbot 2020](https://doi.org/10.1038/s41598-020-62877-0), 13 people retested after three years). It would matter if the memory could go away.

## Can one state hold several guesses?

**Yes.** I had asked for a few candidate places kept apart, because the average of "here" and "there" is a place where one never was. The user objected that the learned representation should hold this. The evidence is on their side.

- **[Kanitscheider & Fiete 2017](https://arxiv.org/abs/1609.09059):** a plain recurrent network of 256 units, noisy steps, walls that all feel alike. Where the true answer was often "multimodal", its error matched a filter with 1,000 explicit guesses, and a method with a single guess did far worse. It "simultaneously entertains multiple possibilities" for which room it is in. It was taught with true positions, over
  up to 300,000 walks.
- **[Shai et al. 2024](https://arxiv.org/abs/2405.15943):** networks taught only to predict the next symbol hold the full odds over the hidden states, and these can be read off linearly. A recurrent network that predicts as well as possible must hold everything about the past that matters for the future.
- **[Dumont et al. 2023](https://doi.org/10.3389/fnins.2023.1190515)** hold a set of places in one vector, as the sum of their codes.
- *Against:* taught with 10,000 walks, a network with explicit guesses did better than one without, the more so the larger the maze ([Ma 2020](https://arxiv.org/abs/1905.12885)). [SLAM-net](https://arxiv.org/abs/2105.07593), which has nothing but its guesses, locates 30% of its trips with one of them and 77% with 128. So several guesses matter, and leaving them to
  emerge may cost data.

## Will a map emerge?

**It may, in the head itself, within one life.** I had written that the memory already is the map and that the head would only know how to find itself. The first half stands: on 25 December I drew a whole maze from above from nothing but the agent's own memories. The second half was too quick.

**In networks:**

| | Where the map is | What it was taught, and what grew |
|---|---|---|
| [SimCore, Gregor 2019](https://arxiv.org/abs/1906.09237) | the state of a recurrent network | To predict its own coming views. In a city it had never seen, "whenever the agent sees a new building, the building appears on a map, and it still preserves the other buildings" |
| [Wijmans 2023](https://arxiv.org/abs/2301.13261) | the state | To reach a goal without sight, in houses new to it. A second agent handed that state takes shortcuts (path efficiency 62.9 to 85.0). Walls can be read from it (overlap 32.5%, against 12.5% from an untrained one) |
| [Ventura 2026](https://arxiv.org/abs/2602.03490) | the state | To predict the next token. In new scenes, 99.2% on pairs of places never shown together |
| Kanitscheider & Fiete 2017 | the state | True positions. It tells 100 rooms it has never seen apart 85% of the time: "a simple form of spontaneous map-building" |
| [CUT3R 2025](https://arxiv.org/abs/2501.12387) | the state | True 3D. It can be asked for views it hasn't had, and forgets beyond the length it was trained on ([TTT3R 2026](https://arxiv.org/abs/2509.26645)) |
| [iMAP 2021](https://arxiv.org/abs/2103.12352) | **the weights,** learned live in one room | Colour and depth only. 1 MB is both the map, in 3D, and what finds the camera (2 to 6 cm off). It rehearses old frames so as not to forget |

**What it took:**
- *Several steps ahead without seeing.* "While next-frame prediction may be sufficient to encode position and orientation, it is necessary to combine expressive generative models with overshoot to form a consistent map" (Gregor). Levenstein needed at least two blind steps, and the sense of direction.
- *No easier route.* In agents with a depth camera, Wijmans found no conclusive evidence of a map: "the learning problem must not admit 'trivial' solutions".
- And in a state it fades for what hasn't been seen for long (Gregor, with an LSTM).

**In the brain,** both kinds:
- *At once, with the memories:* in a new space the code for place starts weak, improves rapidly, and leaves the code of the old space nearly untouched ([Wilson & McNaughton 1993](https://doi.org/10.1126/science.8351520)).
- *Gradually, as a whole:* in mice that merely explore, the activity of the hippocampus takes the shape of the room, along with replay in sleep ([Guo 2024](https://doi.org/10.1016/j.celrep.2024.115028)).
- *Outside the store:* a man without a hippocampus could lay out the region where he grew up as well as others, and knew nothing of the neighbourhood he moved to later ([Teng & Squire 1999](https://doi.org/10.1038/23276)). Another kept the general map and lost the details ([Rosenbaum 2000](https://doi.org/10.1038/79867)); a London taxi driver kept the
  main roads and got lost on small ones ([Maguire 2006](https://doi.org/10.1093/brain/awl286)). In mice, a place code grows slowly in the cortex, and only if the hippocampus is intact ([Mao 2018](https://doi.org/10.1073/pnas.1803224115)).
- *In 3D:* place cells of flying bats cover the volume ([Yartsev & Ulanovsky 2013](https://doi.org/10.1126/science.1235338)); in climbing rats too, less exactly where moving up and down was harder ([Grieves 2020](https://doi.org/10.1038/s41467-020-14611-7)). The bats' grid is ordered only locally ([Ginosar 2021](https://doi.org/10.1038/s41586-021-03783-x)).
- *However abstract:* people finding their way through a made-up space of concepts showed the same grid-like signal as in real space, in much the same regions ([Constantinescu 2016](https://doi.org/10.1126/science.aaf0941)). Two social scales learned on separate days were put together into one two-dimensional map ([Park 2020](https://doi.org/10.1016/j.neuron.2020.06.030)).
- *Caution:* maps have rips that people don't notice ([Warren 2017](https://doi.org/10.1016/j.cognition.2017.05.020)), and searching well doesn't prove one ([Rosenberg 2021](https://doi.org/10.7554/eLife.66175)).

**For Saccade:** a map can grow in three places: in the memories, at once; in the head's state, within a life; in the weights, over a long life with rehearsal (AL1). The likeliest reason for none to grow in the head is that the memory is an easier route. So the design gives it the means and the need, and reads whether it did.

## What is still missing

1. **A reason to learn it.** All our agents were handed the exact place, so none has learned to doubt it (section 1). What was always true leaves no trace. The motion has to drift in training. From the start it could go wrong the other way: a head that knows nothing yet teaches the reader to ignore places. So: grow with exact places
   first, and let the head learn alone against that strict world before both learn together.
2. **A compass, given and not learned.** The brain has one before it sees, and Levenstein's networks formed no map without one. The rover has the direction of gravity and its turn rates; a wrong heading is what carries the place away over long distances.
3. **A way for a map to act.** If the head can only follow the places its memories offer, a map in its state is worth nothing, and none will grow. It needs a correction of its own.
4. **Not counting itself twice.** The head corrects itself with memories that it filed itself. Recognising what it filed a minute ago proves nothing about where it is. In November, wrong corrections bred more of them; the makers of the Tolman-Eichenbaum machine warn of the same ("getting an early [one] wrong will form a bad memory, which
   then influences the memory retrieval many timesteps into the future"). The doubt must grow with the walk, and shrink only when something *old* is recognised.

**And one thing in the code:** today no lesson can reach the place at all. Which memories are looked up is a hard choice, and how two views lie to each other passes no gradient (`PlaceStore.candidates`, `Recall.backward`). Drawing the same frames once more from a place a little to one side needs neither.

## What I would build

It has its own document, for Codex's review: [PLACE.md](../../../saccade/design/PLACE.md). It replaces this afternoon's proposal (positions worked out again from links). It is also what the user asked for on 23 November: a learned place, taught by the world's own prediction. I built it then from five hand-made parts with thresholds, and froze it before the world could teach it anything.

## What this doesn't show

- That a head trained this way works. That takes the fine-tune.
- That the lesson stays as loud once the reader has learned to doubt places. It should get quieter.
- Anything about a real robot's camera, or about being carried away.

## How much I read

- **Whole or nearly:** Kanitscheider & Fiete 2017; Ventura 2026; GTM-SM; World SLAM Model; iMAP.
- **Main parts:** the Spatial Memory Pipeline (main text and methods); Levenstein 2024 (second version: results, discussion, training); the Tolman-Eichenbaum machine (main text, inference, training); Shai 2024 (up to the discussion); Wijmans 2023 (main text); SimCore (introduction, method, city results); Ma 2020 (method, experiments); SLAM-net (method,
  ablations); DVBF-LM (up to navigation); CUT3R (method); AWM-3DFM (introduction, method outline, ablations); Mitchel 2026 (introduction, method, main test); Wang & Solomon 2019 (method, main comparison).
- **Searched for specific statements:** the drone paper (results); Gornet & Thomson 2024 (introduction); Dumont 2023; TTT3R.
- **For the last two sections:** Mamba-3 (introduction, the complex state, its state-tracking results, and its code); MapFormers (introduction, part of the method, navigation results, the appendix on Mamba); S4WM (environments, imagination, reward prediction); R2I (method, maze results); Banino 2018 (searched).
- **Abstract only:** all the studies of animals and people, and Recanatesi 2021, Kutschireiter 2023, Yang 2019, Dobs 2022.
