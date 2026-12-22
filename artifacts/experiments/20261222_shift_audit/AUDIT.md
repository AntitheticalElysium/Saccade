# From a grid seen from above to a camera: what Craftax gave us for free

**For:** the user and Codex, to discuss before anything is built or trained. 22 December 2026.
**Scope:** every part of Saccade, not only the maze arm. Measurements are on CPU, from the 96 held-out mazes and from Craftax's own frames;
no model of ours was used. Nothing here has been fixed yet.
**Corrected the same evening** after Codex's review (`20261222_camera_transfer`): my score divided by the spread of the prediction instead of the target, and my "seen before" was the memory's own
address, not what the camera saw. Every number below is the corrected one. How to proceed: [PROPOSAL.md](PROPOSAL.md).

## Why this was missed

- **I searched for code that mentions the grid** and changed that: about 130 lines. An assumption that Craftax satisfies for free leaves no
  line to find.
- **My tests checked the mechanism, not its use.** "The 3D address finds the same sightings as Craftax's" is true, and says nothing about
  whether those sightings help in a maze. I never looked at what the memory would return.
- **I had listed the viewing direction as a term for the reader and dropped it** while writing the code, without measuring what it carried.
- The reviews since, Codex's and mine, checked the arm against its own specification. The gaps were in the specification.

This time the question was asked of each part: *what does it rely on that was always true in Craftax?*

## The short version

| # | Finding | Kind | Before the pilot? |
|---|---|---|---|
| 1 | The reader isn't told from which direction a place was seen | Broken | Yes |
| 2 | The prompt is painted on the picture, and so into the memory | Broken | Yes |
| 3 | The maze player never walks into a wall | Broken | Yes |
| 4 | What is recalled doesn't say how its view differs from the present one | Gap | Yes |
| 5 | A cell is a patch with a size, a slope and edges, stored as a point | Gap | Partly |
| 6 | Sensed motion reaches neither the belief nor the movement head | Gap | Yes |
| 7 | Body senses and goals have no place of their own | Missing | A first form, for the prompt |
| 8 | The judge asked the memory what the agent had seen, not the camera | Broken | Yes |
| 9 | What is outside the view: the agent cannot ask for it | Missing | No, before a motor |
| 10 | The dream step isn't written for a camera | Missing | No, before dreams |
| 11 | "Location is a learned code, not coordinates" no longer holds | Your call | Decide now |
| 12 | The rover's commands are continuous, our action machinery is not | Missing | No, before the rover |

**The corpus must be collected again** (2 and 3), about 3 hours of CPU. Collection is stopped; its 115 batches serve for tests.

## 1. The reader isn't told from which direction a place was seen

**In Craftax** a place looks the same from everywhere, so any sighting of it will do, and the newest is best. **Behind a camera** it doesn't:

| Copying a remembered cell explains | of the colour there now |
|---|---:|
| Craftax, by day | 85% |
| Mazes | 36% |
| Mazes, views 0–10° apart | 63% |
| Mazes, views 30–60° apart | 4% |
| Mazes, views more than 60° apart | −23%: worse than the average picture |

Half of all recalls join views more than 30° apart. A small learned reader, trained on half the held-out mazes and read on the rest, bounds what the arm could do:

| What the reader is told about each sighting | Colour recalled |
|---|---:|
| its age | 45% |
| **the arm's terms today:** age, distance now and then, offset in the cell | **56.6%** |
| the same, **and the viewing direction** | **63.4%** |
| and which side it was seen from | 65.1% |
| and the true distance, which it can never have | 66.4% |

On places truly out of sight for 65 steps or more, in other mazes, Codex measures +4.9 points [1.0, 8.9] for the direction.

The arm's reader also matches content, which this one doesn't, so it might have
recovered part of the loss. Newest-first is also the wrong preference by itself:
19% against 49% for the most similar view, neither knowing the distance.

- **Precedents:** WorldMem and Context-as-Memory retrieve by how much two views overlap; VMem stores each surface's normal.
- **Brain:** people recognise a scene better from the viewpoints they have had.
- **Options:** (a) add the direction (its cosine and side) to the reader's terms; (b) also store the surface's normal, from neighbouring depths;
  (c) retrieve whole views by overlap, as WorldMem.
- **I'd take (a).** It fits the reader as it is: with the direction in the score, the stick-breaking heads become "the newest *similar* view".
  The terms must also be put on one scale; today they range from 0.5 to about 20.

## 2. The prompt is painted into the memory

The benchmark shows the requested object's colour as a border on the picture. Craftax's status rows were kept out of the place memory; I wrote "there is no display" for the
mazes, which is wrong. The border touches **40% of cells**. **52% of recalled cells** come from one, and **54% of those carry a colour that is no longer the prompt**. Recall
from such a cell into the clear part of the picture is worse than the average picture (−17%), and so is recall into the border (−8%, or −44% once the prompt has changed).

- **Options:** (a) the picture without the border, and the colour as a sense of its own (the benchmark also offers it separately); (b) keep it, and
  leave border cells out of memory, which loses 40% of the view; (c) draw it in a strip below the picture, like Craftax's status rows.
- **I'd take (a).** It is also the first body sense the rover needs (7).

## 3. The maze player never walks into a wall

| | Mazes | Craftax |
|---|---:|---:|
| Moves that are blocked | 0.05% | 21.5% |

Shortest paths through the middle of corridors never touch a wall, and single random actions rarely do. A world trained on this would not know that walls stop you, and a
policy practising in its dreams would learn to walk through them. This is the coverage check you asked for on Craftax, which I didn't repeat for the mazes.

- **Fix:** some mazes with a clumsy player: bursts of the same random command, goals across walls, turning back and looking around. Then a census before training, as for Craftax.

## 4. What is recalled doesn't say how its view differs

In Craftax a recalled cell fits as it is. Here, once the most similar view is chosen, moving and scaling its content by the stored point's own distance raises what it explains
from **52% to 61%**. On places truly out of sight for 65 steps or more, Codex measures +3.9 points [2.8, 5.1]. The reader uses the geometry to choose, then passes on the content without it. Recent frames have the same gap: their position turns the keys, not the values.

- **Precedents:** fine position detail works mostly through the values (2612.00223: 2.87 dB against 0.09); RayRoPE loses accuracy without it; MosaicMem warps the content.
- **Brain:** in Bicanski and Burgess's model, recall passes through a change to the present viewpoint, and so does imagery.
- **Options:** (a) pass the chosen sightings' average view difference along with their content; (b) turn the values too, in recent frames; (c) resample
  the stored content, which needs more than one token per cell.
- **I'd take (a) and (b).** Both are small.

## 5. A cell is a patch, not a point

- **Size.** A cell seen from afar covers several when we come closer. Up to 3 cells wide, footprints raise coverage from 79% to 88% of cells for 11% more candidates.
- **Edges and slope.** **46%** of surface cells span distances 30% apart or more (floor seen at a slant, and edges). We store the centre's.
- **Precedents:** WorldRoPE keeps several distances per patch (+0.25 dB) and its size (+0.07 dB); VMem gives surfaces a radius.
- **I'd now defer** footprints to a comparison of their own: they also raise false matches on places never seen, from 23 to 31% (Codex). A second point per cell waits: with the true distance known, recall rises only from 65.1 to 66.4%.

## 6. Sensed motion reaches neither the belief nor the movement head

In Craftax a command *is* a step. In the mazes there is momentum:

| Share of the step explained | forward | sideways | turn |
|---|---:|---:|---:|
| by the command | 70% | 91% | 96% |
| and by the previous step's sensed motion | 97% | 99% | 100% |

The store and the denoiser get the motion through the geometry. Mamba and the movement head never do, so the belief can't keep track of where it is, and on the rover it could
not tell a wheel that slips from one that grips. Brains keep track of position from their own motion.

**And a shortcut:** the last nine commands alone explain 99.6% of forward motion in this corpus, without seeing anything (Codex; reproduced). A good score here says nothing about
knowing where walls are.

- **I'd add** the sensed motion to what Mamba receives with each frame, and to the movement head.

## 7. Body senses and goals have no place of their own

Craftax draws health, food and inventory on the screen. So perception, the belief, the eye and, above all, *the world's own predictions* got them for free: a dream
draws its own hunger. The rover's battery, motor current, tilt and mission aren't in any picture. EMBODIED.md called them "a small input to Mamba", which is half the job: **the
world must also predict them, or a dream has no battery.**

- **Options:** (a) one more token in the percept, encoded, predicted by the denoiser and decoded like the others; (b) heads that predict them from the belief, like the
  reward; (c) draw them as a gauge in the picture.
- **I'd take (a),** starting with the maze's prompt. DayDreamer puts every sensor into one encoder; π0 gives the robot's state its own tokens.

## 8. The judge asked the memory what the agent had seen

Both my test and Codex's grader called a cell "seen" when a *stored centre* landed in it. A wall can be in full view while the centre of every cell lands beside it. Asking the camera instead,
from the recorded depth images (`visible.py`), and from the simulator (Codex):

| Surface cells of the panel | Old judge | Depth images | Simulator (Codex) |
|---|---:|---:|---:|
| Last seen 65 or more steps ago | 17,866 | 3,406 | 3,526 |
| of the old judge's 17,866: in view within the last 8 steps | — | 14,670 | 14,185 |
| of the old judge's 17,866: truly 65 or more | — | 2,530 | 2,442 |

- **Fix:** label by visibility from the depth images. It agrees with the simulator within 4% and needs no simulator, so it will work on a rover.

## 9. What is outside the view

Craftax's view surrounds the player. An 80° camera hides most of what is around. In the mazes the requested object is in view 15% of the time, and **seen before but out of view 66%
of the time**. The denoiser can recall only what the present view would show, and Mamba's read asks about situations, not places. AGENT.md lists "the agent's own read of memory,
off-screen places included" as deferred. For a first-person agent that is the main use of memory.

- **Not needed for AP1. Needed before a motor (AW1).** To design together: a read around the body, in every direction, given to the choice.
- **Brain:** Bicanski and Burgess place exactly such a window in parietal cortex: a map of what surrounds the head, filled from memory.

## 10. The dream step isn't written for a camera

A dreamed step must sample a motion, move the camera, recall at the new view, draw the picture, read its distances and only then store it. The parts exist; the step doesn't.
In Craftax a wrong dreamed step is off by one cell. Here errors in angle and distance add up, and a badly read distance stores a wall in the wrong place.

## 11. "Location is a learned code, not coordinates"

We agreed on 23 November that where the agent is would be a learned code: "nothing in it is a grid, an integer address or a Craftax fact". **The maze arm replaced that code with exact
geometry, and I didn't tell you.**

- **For geometry:** every 3D world model and robot I read uses it (Mirage, MosaicMem, WorldMem, RayRoPE, SLAM). Turning a head by 19° is not something to relearn from pixels at
  our budget. What stays learned: which sighting to trust, how to use it, and the agent's own motion in dreams.
- **Against:** it is an exact fact about the world, where you wanted a vague notion; and it assumes the position is known.
- **A middle way:** geometry as a *sense* (an inner ear and a depth sense), its error growing with distance travelled, footprints widening with it. The belief is never given coordinates.
- **I'd take the middle way,** exact in the mazes, uncertain on the rover.

## 12. The rover's commands

Mamba, the denoiser, the movement head and the planned motor all take one of N commands. The rover's are a speed and a turn rate. Either a fixed set (say 15 pairs), which keeps
everything we have, or continuous commands, which change four parts. To decide with the mission.

## Parts whose job changes, without breaking

| Part | What changes | Suggestion |
|---|---|---|
| **The screen record** | Its proven job was hidden clocks and the status rows (a status cell correlates 0.92 with itself 16 steps earlier). Mazes have neither. On the map it behaves the same in both worlds (0.48) | Keep; measure what it adds |
| **Cells encoded alone** | The reason was "a token means one place". A camera cell doesn't | Keep for the pilot: 16 numbers still hold 99.4% of a patch. Reopen if tokens lose the objects |
| **The one-pass write** | A stored value already contains what was just recalled. In Craftax that was the same view; here it blends viewpoints | A risk to read in the pilot: recall with and without writing it |
| **The eye** | Its credit looks one step ahead. Here a look pays when we return. There is detail to find (10% of colour variance lost, 8% in Craftax) | Test it on a maze world before trusting it; then design a memory credit |
| **Light** | One code for the whole frame. Fine in mazes: brightness varies 21% from content alone, 28% in Craftax by day | The rover needs a local version, for shadows |

## What holds, checked

| Assumption | Evidence |
|---|---|
| Coarse cells show the objects | No object in view is narrower than a coarse pixel; the median is 10 pixels wide |
| 16 numbers per coarse token are enough | 99.4% of the patches' variance |
| Our step counts still make sense | One step changes the picture more than in Craftax (0.24 against 0.15 of its spread), not less |
| The four-frame window | 8.0% of surface cells were last in view before it |
| Mazes truly need memory | 6.1% of cells show something last in view more than 8 steps ago; 3.5% in Craftax. (My first figure, 26%, came from the memory's own address) |
| The predicted frame's depth never leaks; streaming equals training; exact resume; Craftax addresses | Tested earlier, unchanged |
| The movement head's range | All 96,000 held-out steps fit |
| The sky's distance; the order inside one frame | No effect in the mazes |
| Mamba's own read of memory; reward, continuation and balancing of losses | Nothing in them refers to space |

## Not checked, because it needs the GPU or a trained world

- Whether the reader, with content matching, makes up part of (1).
- How fast a wrong dreamed motion or distance ruins a dream.
- Whether the glimpse, the record and the write echo behave as argued above.

## Suggested order, if you both agree

1. Settle 1–8 and 11.
2. Write them, with tests that look at what is *recalled*, not only at how.
3. Recollect the corpus: clean pictures, the prompt apart, players that bump and look around. Take the census before training.
4. On the GPU: correctness, gradients, speed.
5. One pilot of a few hours, read with the corrected judge.
6. Discuss, then the full run.

## Reproduce

`PYTHONPATH=../20261222_maze_3d:. python -P <script>`: `appearance.py` (1, 2), `choose.py` and `reader.py` (1), `warp.py` (4), `assumptions.py` (5, 6, 9, holds), `census.py` (3), `visible.py` (8);
`../20261222_maze_3d/footprint.py` (5). Outputs beside them.

**Held-out data.** `census.py` read shards 2 to 39, which include the mazes set aside as FINAL (6 to 9), for totals only. The new corpus takes new seeds, and its FINAL mazes stay closed.

**Sources:** [WorldMem](https://arxiv.org/abs/2504.12369) · [Context as Memory](https://arxiv.org/abs/2506.03141) · [VMem](https://arxiv.org/abs/2506.18903) ·
[MosaicMem](https://arxiv.org/abs/2603.17117) · [Mirage](https://arxiv.org/abs/2606.09828) · [RayRoPE](https://arxiv.org/abs/2601.15275) · [WorldRoPE](https://arxiv.org/abs/2610.16337) ·
[Rotary frequencies](https://arxiv.org/abs/2612.00223) · [DayDreamer](https://arxiv.org/abs/2206.14176) · [Memory Maze](https://arxiv.org/abs/2210.13383) ·
[Bicanski & Burgess 2018](https://elifesciences.org/articles/33752) · [viewpoint dependence](https://doi.org/10.2466/22.24.27.pms.114.1.301-309)
