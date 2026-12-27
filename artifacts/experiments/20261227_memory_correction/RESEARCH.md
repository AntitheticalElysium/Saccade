# How a memory gets corrected: the brain, robots, and Saccade

**For:** the user and Codex. 27 December 2026. Reading only: nothing was run. The user's questions: does the brain ask "where am I?", and does it ask on purpose or by itself? How exactly does
memory work, and is a memory corrected or overwritten? How do robots do it? The design at the end is **proposed**; what is already agreed is marked.

**Superseded the same evening** for its design (section 6): the user proposed a running, learned belief of the place, and old memories are never re-placed ([PLACE.md](../../../saccade/design/PLACE.md)). The research stands.

## The answer in short

1. **Nobody rewrites old evidence to fix a position.** Robots keep each observation as it was taken and change only the estimate of where it was taken from. In the brain, what happened and where are
   carried by different cells, and what shifts is the map's alignment.
2. **The brain does edit some memories,** which I had denied this morning. It happens when something recalled is contradicted in what seems the same situation. If the situation seems different, a
   second memory is made and the first becomes harder to reach. Little is erased.
3. **One question decides which:** *is this the same thing, slightly off, or something else?* Leading models of memory change and of place cells are the same computation.
4. **For Saccade:** store what was sensed, never where in the world it was. Positions are worked out from the memories and can be worked out again. Then there is nothing in memory to correct.

## 1. "Where am I?" in the brain

| | How | Evidence |
|---|---|---|
| **By itself, all the time** | Position follows one's own movement. People told to ignore a movement can't: they do worse, unless they are given time to undo it by thinking | [Farrell & Thomson 1998](https://doi.org/10.1080/713755776), [May & Klatzky 2000](https://doi.org/10.1037//0278-7393.26.1.169) |
| **Seemingly again about 8 times a second** (rats) | When the lights turn one familiar room into another, place cells flicker between the two maps, often a whole map per theta cycle, then settle. The authors suggest that recalling anew every cycle corrects errors. On the move, the same region alternates between two possible paths at that pace | [Jezek 2011](https://doi.org/10.1038/nature10439), [Kay 2020](https://pmc.ncbi.nlm.nih.gov/articles/PMC7126188/). Theory: storing and recalling take turns within each cycle ([Hasselmo & Stern 2014](https://pmc.ncbi.nlm.nih.gov/articles/PMC3918488/)) |
| **When lost: another, slower process** | Three questions: which place is this, where in it am I, which way do I face? Mice use different cues for the first and the last: patterns for the place, the room's shape for the direction | [Julian 2018](https://pmc.ncbi.nlm.nih.gov/articles/PMC6161705/), [Julian 2015](https://doi.org/10.1073/pnas.1424194112) |
| **On purpose** | Rats rear up or sweep their head; activity during a sweep predicts a new or stronger place field on the next pass. Bees, wasps and ants record views near their nest before they forage. In mice, a pathway from the frontal cortex can start a recall | [Monaco 2014](https://pmc.ncbi.nlm.nih.gov/articles/PMC4036486/), [Collett & Zeil 2018](https://doi.org/10.1016/j.cub.2018.04.050), [Rajasethupathy 2015](https://doi.org/10.1038/nature15389) |

So it is the same memory, asked automatically. The deliberate part is mostly *acting to get a better cue*.

## 2. The life of a memory

1. **Stored at once, as an index.** A sparse set of hippocampal cells points to what the senses' own areas were doing ([Teyler & Rudy 2007](https://doi.org/10.1002/hipo.20350), [Goode 2020](https://pmc.ncbi.nlm.nih.gov/articles/PMC7486247/)). One pass
   can be enough to make a place field ([Bittner 2017](https://pmc.ncbi.nlm.nih.gov/articles/PMC7289271/)).
2. **What and where come apart.** The cells that index an experience stay tied to the context, while their own place fields move ([Tanaka 2018](https://doi.org/10.1126/science.aat5397)).
3. **Links are separate from contents.** Two memories are tied by the few cells they share. Silencing those breaks the tie and leaves both memories whole ([Yokose 2017](https://doi.org/10.1126/science.aal2690); [Abdou 2018](https://doi.org/10.1126/science.aat3810)).
4. **Recalling changes them.** Proposed rule: what comes back strongly is strengthened, what comes back half-way is weakened, which moves rivals apart ([Ritvo 2019](https://pmc.ncbi.nlm.nih.gov/articles/PMC6698209/), a theory with mixed tests).
5. **Rest and sleep re-link and re-fit.** After a strong shock, mice at rest replayed it together with a harmless memory two days old, and came to fear that place too ([Zaki 2025](https://doi.org/10.1038/s41586-024-08168-4)). Place cells' activity in
   sleep predicted their fields on the next visit, even where these had moved ([Maboudi 2024](https://doi.org/10.1038/s41586-024-07397-x)).
6. **Over weeks, detail fades into gist** ([Klinzing 2019](https://doi.org/10.1038/s41593-019-0467-3); in mice inside the hippocampus itself, [Golbabaei 2025](https://doi.org/10.1016/j.cub.2025.09.005)).
7. **Forgetting is mostly losing the way in.** After interference, stimulating the first memory's cells brings it back, and so do similar cues ([Autore 2023](https://doi.org/10.1016/j.celrep.2023.112999)). After relearning, new
   cells carry the memory and the old ones are disconnected but still work when stimulated ([Cho 2021](https://doi.org/10.1016/j.cub.2021.10.004)). Same after drug-induced amnesia ([Ryan 2015](https://doi.org/10.1126/science.aaa5542)).

## 3. When something doesn't fit

| What doesn't fit | Brain | Robots |
|---|---|---|
| **I'm slightly off** | The position slides to the landmark ([Gothard 1996](https://doi.org/10.1523/jneurosci.16-24-08027.1996)). Rats' compass cells reset at home ([Valerio & Taube 2012](https://pmc.ncbi.nlm.nih.gov/articles/PMC3458173/)) | A filter pulls the estimate to what is recognised |
| **I'm far off** | It jumps, or a new map is made ([Knierim 1998](https://doi.org/10.1152/jn.1998.80.1.425)). After large errors the compass takes a new zero and keeps it. People follow a moved landmark up to 90°, then trust their steps ([Zhao & Warren 2015](https://doi.org/10.1177/0956797615574952)) | Start a new map, join it when a known place returns ([ORB-SLAM3](https://arxiv.org/abs/2007.11898)) |
| **I count my steps wrongly** | The step counter itself is re-tuned ([Jayakumar 2019](https://doi.org/10.1038/s41586-019-0939-3)) | Calibration. In Codex's test, 17 of 48 trips home became 34 |
| **Old places are misplaced** | Near the change the map shifts by up to 42 cm; far from it, hardly ([Krupic 2018](https://pmc.ncbi.nlm.nih.gov/articles/PMC6331044/)). Two joined rooms are stitched at the seam at once ([Wernle 2018](https://doi.org/10.1038/s41593-017-0036-6)), and become one map over days ([Carpenter 2015](https://doi.org/10.1016/j.cub.2015.02.037)) | Shift the path between two recognised places. Contents move along, unchanged (below) |
| **The world changed** | Same situation: the memory is edited. Another: a second memory, the first kept ([Gershman 2017](https://doi.org/10.7554/eLife.23763)). People who notice and remember the change recall the new version *better*; those who forget that it changed mix the two up ([Wahlheim & Zacks 2019](https://pmc.ncbi.nlm.nih.gov/articles/PMC6312502/)) | Keep a new "experience" beside the old one, tied to the same place ([Churchill & Newman 2012](https://eng.ox.ac.uk/media/5618/2012icra_wsc.pdf)) |
| **The way is blocked** | Replayed routes soon go round the new barrier, while most place cells stay put ([Widloski & Foster 2022](https://pmc.ncbi.nlm.nih.gov/articles/PMC9473153/)) | Change a link, not the places |

**One principle under it.** Gershman's model asks whether an old cause or a new one produced what is seen: old cause, edit; new cause, new memory. [Sanders, Wilson & Gershman 2020](https://doi.org/10.7554/eLife.51140)
explain place-cell remapping with the same model. Position and memory are corrected by the same question.

**The map is not always consistent, and people don't notice.** In a virtual maze with hidden "wormholes", shortcuts showed rips and folds that no single map could hold, and nobody was aware of it. The authors
conclude that people keep a graph of places with rough local distances ([Warren 2017](https://doi.org/10.1016/j.cognition.2017.05.020)). Rats' maps do become global with experience (Carpenter). Both happen.

## 4. Disputed, or not known

- **Editing after recall is contested in people.** Four direct replications of a classic study failed ([Hardwicke 2016](https://doi.org/10.1073/pnas.1601440113)); a review calls it "viable but hotly contested" ([Elsey 2018](https://doi.org/10.1037/bul0000152)). In animals the evidence is broad,
  with failures too ([Lee, Nader & Schiller 2017](https://pmc.ncbi.nlm.nih.gov/articles/PMC5605913/)).
- **I found no study that shows an animal re-filing its old memories after finding out that it had been lost.** Closest: maps that become global over days, and whole maps that turn together between days ([Kinsky 2018](https://pmc.ncbi.nlm.nih.gov/articles/PMC6331214/)).
- "Replay repairs the cognitive map" ([Bazarjani, October 2026, preprint](https://doi.org/10.64898/2026.10.20.760493)) is a model plus old recordings of four rats, and what it repairs is which place is the goal.
- That storing and recalling alternate with theta is a theory. Crawling bats show theta only in brief bouts, people at lower frequencies.

## 5. How robots do it, with numbers

- **NASA's Perseverance** keeps a database called [PLACES](https://pds-geosciences.wustl.edu/missions/mars2020/places.htm). Every picture carries the index of the stop where it was taken. Where that stop is, is a separate "solution", and "once a solution is defined, it may never be
  changed for any reason": a better estimate is added beside it. Three views exist: what the rover believed; the stops that the team located on orbital photos (within 0.5 m); and the **whole path in between, turned and stretched to fit** those stops. The manual
  admits that spreading the error evenly is an approximation, because "the true distribution of errors is not known".
- **What happens if places are stored as world coordinates:** on a 2026 robot, 761 recognitions moved past positions by 2 to 11 m (medians per run). Points frozen at storage ended 2.75 m from their object (median), over a metre off for 86% of 1,667 objects. Its fix: each
  observation is "an immutable event" in the frame where it was seen ([P-PoseMem](https://arxiv.org/abs/2609.15475)).
- **Using it to find the way:** an agent given perfect knowledge of the building still failed 35 of 128 tasks, 24 of them because it misjudged where it or the goal was, or matched a remembered place to the wrong opening. Tying each memory to where it stood, letting it revise
  *earlier* judgments of where it was ("the original observation and route are kept"), and drawing its route into the present view: 105 of 128 tasks instead of 90, and 12 instead of 8 of 20 on a real robot. With drift of 0.55 m it fell from 82 to 74% ([SCOPE, 22 December 2026](https://arxiv.org/abs/2612.37020)).
- **The brain-inspired robot** ([RatSLAM 2008](https://doi.org/10.1109/TRO.2008.2004520)) mapped a suburb with one camera: memories are tied by the measured motion between them, and their positions are nudged all the time, half-way, until they fit the ties.
- **Don't trust one match.** [CROSS (NeurIPS 2026)](https://arxiv.org/abs/2605.02227) keeps a recognition as a guess until the following motion agrees with it. We found the same in November.
- **Being lost looks like a changed world.** The [SLAM Handbook](https://asrl.utias.utoronto.ca/~tdb/slam/) (section 15.3): with the position off by a metre, known objects "appear to be absent". And summing up old measurements means "baking in" errors that can't easily be corrected later.

## 6. What it means for Saccade

**Agreed by the user, 27 December:** positions are fuzzy, and they get corrected. **Provisionally:** "where am I?" is one more question to the same memory.

**Proposed: a memory never says where in the world it was.** It holds what was sensed, measured from the camera, how the agent had moved since the moment before, and which earlier moment it recognised. Positions are *worked out* from these, with their doubt, and worked out again when
something is recognised. Nothing stored is ever changed.

| | Today (maze version) | Proposed |
|---|---|---|
| **What was seen** | each cell's look, and its point **in the world** | each cell's look and distance, **from the camera** |
| **How it moved** | stored already (the field `moved`) | the same |
| **What it recognised** | – | one more field: which moment, how far from it, how sure |
| **Positions** | exact, given | a table beside the memory, one line per moment, with its doubt |

Why this fits what we have:

- **A tie between two memories is just a field of the later one.** The rule of 25 December (a field is whatever an organ delivers) covers it: here the organ is recall itself. No graph has to be built.
- **"Is it the same, or something else?" is already in the formula:** the learned "nothing" that competes with every match. A match slides the position, by more the greater the doubt. "Nothing" means new ground: just store.
- **The deliberate version needs no module.** Looking round when unsure should pay by itself, for the eye and later the motor.

**A danger to design for.** For ground that changed, our reader lets the newest sighting win. A lost agent files new sightings in the wrong place, and there the newest would win over the right old one. So every memory's doubt about its place must be visible to whoever reads it.

**Where the past has to be re-fitted, and where not.** Once a place is recognised, everything stored around *that* moment is in the right place around the agent, without moving anything, because it was tracked over a short stretch. Re-fitting the whole path matters only when far-apart
places are compared, for a shortcut for instance. In November it gained nothing. So it comes last.

### Field by field

| Field | Can it be wrong? | What happens |
|---|---|---|
| Where | Yes, and the error adds up | Worked out again, never stored |
| Distance to what is seen | Yes, but each measurement is new | Fuzzy |
| How it moved | Yes, a little each step | The world and the belief learn the slip, like the brain's step counter |
| How it looked | No: that is how it looked | A new sighting beside it |
| What came of it | No. But what it *means* can change later | The value learned at rest (AL1), not the memory |
| When | No, the clock is exact. People rebuild dates | Nothing |
| What it believed | It was believed then | Codes of a younger network are encoded again, in long lives only |

**Where we'd part from the brain.** It edits and fades memories partly because room is short, and pays with false memories. We can keep the evidence. When a rover's memory must shrink, only stretches whose places have settled should be summed up.

### Open, before any code

1. **What teaches the question?** The simplest answer is the loss we have: a wrong position recalls the wrong things, and the next picture suffers. Whether that signal is strong enough is unknown.
2. **Lookalikes.** Sand looks like sand. November's lesson: recognise by the whole view, confirm by the arrangement of its parts and by the next few steps.
3. **Fuzzy search costs candidates** (+11% for places up to three cells wide), brings more false matches on ground never seen (23 to 31%, Codex), and needs a change to our reading code.

### A test that could fail

In the mazes, after the AP1 already agreed, by a short fine-tune: replace the exact position by one built from sensed motion with a drift like a real robot's (about 2% of the distance, plus heading). Compare exact position (the ceiling), drift alone, drift with the question, and drift
with *wrong* moments recognised. If the last does as well as the third, the gain isn't recognition. The frozen maze judge grades it; it never touches our memory code.

## 7. How much I read

- **In full, or all but methods:** Julian 2018; Valerio & Taube 2012; Krupic 2018; Carpenter 2015; Lee, Nader & Schiller 2017.
- **Main parts:** Campbell 2018 (results and model: landmarks hold the grid when the mismatch is small and lose it when it is large); Hasselmo & Stern 2014; Gershman 2017; Sanders 2020; Mau 2020; Ritvo 2019; Wahlheim & Zacks 2019 (theory part); Zaki 2025; the PLACES manual;
  P-PoseMem; SCOPE; SLAM Handbook 15.3.
- **Introduction and method, or a section:** Churchill & Newman 2012; CROSS; Khronos 2024; Biber & Duckett 2005; BundleFusion 2017 (section 5).
- **Searched for specific statements:** ORB-SLAM3; RTAB-Map; RatSLAM 2008; the October preprint on replay; Widloski & Foster 2022.
- **Abstract only:** all others.

Earlier work on the same question: [November's location experiments](../20261124_learned_location/RESULTS.md), and the December reading in the project notes (SMORE, RSLAM, RayRoPE, WorldRoPE).
