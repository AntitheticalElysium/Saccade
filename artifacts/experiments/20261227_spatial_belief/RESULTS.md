# A learned sense of place: what the literature says, and three checks

**For:** the user and Codex. 27 December 2026. The question and the predictions are in [PLAN.md](PLAN.md), written before the results. Nothing was trained; the graphics card was left to Codex.

**The user's idea.** Saccade keeps a running belief of where it is, with its doubt. A small head refines it at every step from sensed movement, what it sees, Mamba's belief and what the shared memory brings back. Old memories are never corrected; new ones are just added. Could this grow from the
losses we have, without a graph of positions or an explicit loop closure? Is it closer to the brain? What is missing?

## The answer in short

1. **The idea is better than what I proposed this afternoon** (positions worked out again from links), and it needs no graph. Correcting only the present brings about nine tenths of what fitting every position again would bring, in having a right memory within reach (simulated walks, with an ideal head).
2. **Our loss holds the lesson.** For today's maze agent, being off by 25 cm already makes the error of the next picture 2.2 times larger (the sky left out); losing every old memory, 1.5 times. Up to about a metre and 40 degrees, a step towards the right place nearly always helps. Further off there is no slope left, but the right place still foresees better than a
   wrong one in nearly every frame. So a head can learn small corrections by sliding, and finding itself again by *choosing between guesses*.
3. **It won't grow by itself in the agents we have.** They are handed the exact place, so Mamba holds hardly any sense of place, and the world trusts places blindly. The motion must drift in training.
4. **It is much closer to the brain:** close to the leading model of the hippocampus. The brain, though, is born with its compass.
5. **Missing from the idea as stated:** several guesses rather than one smooth estimate; a compass, given; a reader that prefers the visit it has just recognised to whatever is newest; and care not to take its own recent memories for evidence.
6. **It has been done in pieces, never whole:** I found no model that has the doubt, its own memories as evidence, prediction as the only teacher, and real drift. Good for a publication, and the main risk.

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
- **But the right guess nearly always wins.** Given the right place and a wrong one, the next picture prefers the right one in 94 to 99% of frames, however far off the other is. So a lost agent can't slide home, but it can *choose*, if it holds several guesses and one of them is right.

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
  The first is what recall does in people: what comes back brings its neighbours in time ([Kahana 1996](https://doi.org/10.3758/BF03197276)). It may need no new part: our askers are already told how old a match is, so they could ask for others of that age.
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

## Will a map emerge?

**In Saccade the memory already is one.** On 25 December I drew a whole maze from above from nothing but the agent's own memories, placed by the exact positions it had been given. What the head adds is the thread that holds them together: where each was taken, as far as the agent could tell. Nothing else has to store the map.

So the head isn't a geolocaliser in the usual sense, one that tells where on Earth a photo was taken because its weights hold the Earth. Its weights hold only *how to find oneself*. The map of each new world is in the memories and starts empty. That is the division of labour of the Tolman-Eichenbaum machine too: weights that
know how space works, shared by all worlds, and memories that say what is where in this one.

The map won't be exact everywhere, and needn't be: around the agent it fits, far away it may be off by the drift. People's maps have such rips too, and they don't notice ([Warren 2017](https://doi.org/10.1016/j.cognition.2017.05.020)).

## What is still missing

1. **Several guesses, not one average.** From the look alone, our agent's best match lies within 2 m of here about half of the time (53%), 78% from nearly the same standpoint ([recall panel](../20261225_recall_panel/RESULTS.md)). "Either here or there" can't be said by one smooth estimate: its average is a place where one never was.
   The head should hold a few candidate places while it is unsure, and let the next picture choose (section 1).
2. **A reason to learn it.** All our agents were handed the exact place, so none has learned to doubt it (section 1). What was always true leaves no trace. The motion has to drift in training. From the start it could go wrong the other way: a head that knows nothing yet teaches the reader to ignore places. So: grow with exact places
   first, then let them fade.
3. **A compass, given and not learned.** The brain has one before it sees, and Levenstein's networks formed no map without one. The rover has the direction of gravity and its turn rates; a wrong heading is what carries the place away over long distances.
4. **A reader that prefers the visit it has just recognised** over whatever is newest (section 2).
5. **Not counting itself twice.** The head corrects itself with memories that it filed itself. Recognising what it filed a minute ago proves nothing about where it is. In November, wrong corrections bred more of them; the makers of the Tolman-Eichenbaum machine warn of the same ("getting an early [one] wrong will form a bad memory, which
   then influences the memory retrieval many timesteps into the future"). The doubt must grow with the walk, and shrink only when something *old* is recognised.

**And one thing in the code:** today no lesson can reach the place at all. Which memories are looked up is a hard choice, and how two views lie to each other passes no gradient (`PlaceStore.candidates`, `Recall.backward`). Trying a few candidate places and letting the next picture weigh them needs neither.

## What I would build (proposed; awaiting the user)

```
 sensed movement ──► move the place I believe in; its doubt grows
                     (how much: Mamba knows how the ground behaves here)
        what I see ──► ask the memory "where have I seen this?" ──► a few earlier moments
                                                                       │
                     HEAD (small, learned): stay, slide or jump ◄──────┘
                     keeps two or three guesses while unsure
                                │
          ┌─────────────────────┴──────────────────────┐
          ▼                                            ▼
 the world asks its memory from there,        this moment is filed under the place I
 more loosely the greater the doubt           believed in, and how sure I was; for good
          │
          ▼
   next picture: right place, right memories; wrong place, wrong picture  ──► teaches the head
```

- **Only one part is new:** the head. The world's asking changes a little: it has to look more loosely when in doubt. The question "where have I seen this?" is the shared way of asking; the place I believed in and its doubt are one more field of each memory, by the agreed rule that a field is whatever one of the agent's organs delivers.
- **It replaces this afternoon's proposal** (positions worked out again from links). What stays of it: what was seen is kept as measured from the camera. I would also keep, for each memory, which earlier moment was recognised then: one number, which leaves the full fit possible if we ever need it.
- **It is what the user asked for on 23 November:** a learned place, taught by the world's own prediction. I built it then from five hand-made parts with thresholds, and froze it before the world could teach it anything.

**The test,** after the maze AP1 already agreed, by a short fine-tune, never a second full run: the exact place fades into drifting motion. Four versions: exact place (ceiling), drift alone, drift with the head, drift with the head fed another maze's memories. If the last does as well as the third, the gain isn't recognition.

## What this doesn't show

- That a head trained this way works. That takes the fine-tune.
- That the lesson stays as loud once the reader has learned to doubt places. It should get quieter.
- Anything about a real robot's camera, or about being carried away.

## How much I read

- **Whole or nearly:** World SLAM Model. GTM-SM (in November; its appendix D again tonight).
- **Main parts:** Ventura 2026 (up to binding); the Spatial Memory Pipeline (abstract to discussion and most of the methods; its equations are pictures I couldn't read); Levenstein 2024 (second version: results, discussion, training); DVBF-LM (introduction, SLAM results, its transition model); AWM-3DFM (introduction, method outline, ablations);
  Mitchel 2026 (introduction, method, main test).
- **Searched for specific statements:** the Tolman-Eichenbaum machine (path integration, inference, training); the drone paper (results); SLAM-net (overview, ablations); Wijmans 2023; Gornet & Thomson 2024 (introduction).
- **Abstract only:** Recanatesi 2021, Hardcastle 2015, Knierim 1995, Nardini 2008, Ajabi 2023, Kutschireiter 2023, Wei 2025, Tan 2015, Langston 2010, Kahana 1996, Jezek 2011, Warren 2017.
