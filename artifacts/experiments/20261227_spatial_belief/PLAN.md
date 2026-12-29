# A learned sense of place: can it grow from what we have?

**For:** the user and Codex. 27 December 2026. Written before any result. **Nothing is trained,** and nothing runs on the graphics card (Codex's four motors are training there).

**The user's idea.** Saccade keeps a running belief of where it is, with its doubt. A small head refines it at every step from sensed movement, what it sees, Mamba's belief and what the shared memory brings back. Old memories are never corrected; new ones are just added. Could this grow from the
losses we have, with no graph of positions and no explicit loop closure?

Three questions decide it. Each has a rival answer and a control that tells the two apart.

## 1. Does our loss teach where one is?

- **Claim.** The further off the belief is, the worse the next picture gets. So a step back towards the truth pays, and the loss itself can teach the head.
- **Rivals.** (a) The loss hardly notices, because the last frames already show nearly everything. (b) It notices, but beyond some distance it is flat: it says "wrong" without saying which way to go.
- **Measured.** The maze agent that grew with one way of asking (two fifths of a training), on held-out mazes. Its memories older than 64 steps are moved and turned as a whole around the camera, as they would lie for an agent that is off by that much. The last 64 steps stay, since they drifted along with it.
  0.25 to 8 m in one random direction, 2.5 to 160 degrees to one random side. Same frame, same noise, four noise levels.
- **Controls.** The exact place; the same frame without its old memories (what being completely lost costs).
- **Read.** The error on cells unseen for 65 steps or more, and on the whole picture. And, frame by frame: from this far off, does going half-way back lower it?
- **Rules out.** If the whole picture doesn't notice an error of 1 m, today's loss can't be the only teacher. If going half-way back stops paying beyond some distance, no gradient brings a lost agent back from there: it has to recognise the place and jump.

## 2. Is it enough to correct the present?

- **Claim.** If the belief is corrected whenever an old place is recognised, and old memories stay where they were filed, then what is recalled is nearly as right as if the whole past had been fitted again.
- **Rival.** What was filed while it was off stays there as a ghost, and misleads.
- **Measured** (`drift.py`). No network: the true walks and distances of held-out mazes (about 370 m each), and made-up outings of a rover: six days from one base, about 200 m a day on open ground, out one way and back another, with a turn on the spot each morning. Sensed motion drifts. Two strengths: a good robot
  (2% slip that changes every 20 m, 1 degree per 100 m) and a poor one (5%, 5 degrees). An old standpoint can be recognised within 1 m and 15 degrees in the mazes (the recall panel: the look finds it then 78% of the time), within 3 m and 30 degrees in the open (assumed). Each such step succeeds
  half of the time, to within 10 cm and 1.5 degrees.
- **Conditions.** All of them get the same steps and believe the same recognitions.

| | What it does |
|---|---|
| Exact places | the ceiling |
| Never corrected | the floor |
| **Present corrected** (the user's idea) | a recognition pulls the present towards where that old moment was filed, the more so the less sure the agent is. One that is too far off isn't believed, unless it is the third in a row to say the same. Nothing filed is touched |
| Same, recognised visit first | the reader prefers memories from around the moment that was just recognised |
| Present and last stretch | the stretch walked since the last recognition bends along with the present, once |
| **All fitted again** (the graph of positions) | every pose, by least squares over all steps and recognitions, at each moment; a recognition that fits badly counts for less |

- **Then the same with one recognition in ten wrong:** a random old standpoint is taken for this one.
- **Read.** For cells whose surface was seen 65 steps ago or more: is the newest memory filed there the right surface (within 0.5 m)? Is any?
- **Rules out.** Within 3 points of fitting everything again: no graph is needed, at these distances. More than 10 points behind: adding memories isn't enough.

*The panel of questions 1 and 3:* held-out mazes 1 to 24 of the frozen panel (planned: 1 to 40; cut for time before any of their results were seen). Maze 0 was the trial.

*Changed after trials on one walk of each kind (number 0), which are left out of the results:* my first agent jumped fully onto every recognition and did worse than one that never corrects, because a recognition has its own error; it has to weigh. It also refused right recognitions, because I had reckoned
its doubt wrongly, and could stay lost for good after a mistake. And I replaced "the reader knows how sure the agent was when filing", which changed nothing, by the two cheap remedies in the table. The graph was made robust to wrong recognitions at the same time.

*A mistake found by my own checks* (`test_drift.py`), after a first full run: the mazes' camera looks 5.7 degrees down, and I had it level, so a quarter of the points fell in the wrong cell. The maze walks were run again; the rover's have their own camera and stand.

## 3. Has a sense of place already grown in Mamba?

- **Measured.** The same lives as in 1. From Mamba's state after each frame, by ridge regression on other mazes: where was I 8, 32 and 128 steps ago, seen from here? Where did I start? Mamba is told its own motion at each step; the exact place goes only to the memory's geometry.
- **Rival.** If something is found: any recurrent network would carry it. Control, only then: the same network before training.
- In November nothing was found in Craftax, where Mamba wasn't told its motion ([belief_map](../20261123_belief_map/RESULTS.md)).

## Already known, not measured again

- **From the look alone,** the best match lies within 2 m of here about half of the time, when such a memory exists: 53% ([recall panel](../20261225_recall_panel/RESULTS.md)). So one guess isn't enough.
- **November** ([learned location](../20261124_learned_location/RESULTS.md)): following the last views cut the drift from 6.1 to 0.9 cells; re-placing old memories gained nothing on top.

## Predictions

1. On cells unseen for long, the error grows up to 1 to 2 m (half a corridor to one) and about 20 degrees, then stays flat near "no old memories". On the whole picture it barely shows: a few percent.
2. In the mazes, correcting the present comes within a few points of fitting everything. On the rover's outings it falls behind near the base, where each day's return meets the first day's memories. With wrong recognitions the order may turn: a fit spreads a mistake over the past, a jump doesn't.
3. Eight steps back: yes. A hundred and twenty-eight, or the start: no.

## What it can't say

Whether a head trained this way would *work*. That takes a training: the short one already proposed for after the maze AP1 ([RESEARCH.md](../20261227_memory_correction/RESEARCH.md)).
