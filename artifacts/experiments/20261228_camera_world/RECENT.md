# Should the four most recent views move with a correction?

[PLACE.md](../../../saccade/design/PLACE.md) proposes using accumulated local displacements for the temporal window. The experiment uses the predicted camera to query older evidence, and files each picture under the posterior. For a single earlier observation the two rules coincide. For observations further back than one step, the difference includes the corrections made between then and now. The geometry in the published store is a separate issue. It is left intact.

Use the joint camera pilot and both sensing conditions, with no new training. For each lag of 1–4, compare relative position error and orientation error to the camera that would result from integrating only the intervening movements. Use exact geometry just to grade relative displacements. Then change the **temporal** rotations alone and replay the complete pictures for the same 24 mazes. Keep the location queries of long memory, P1's sensory field, the old observations, movement and the short reader's estimate unchanged. A change in loss would reveal an immediate effect on this early learned world, not establish an improvement from training with it.

A legacy command of motion inferred from the **current picture** cannot be substituted for the current sensed displacement in these rotations. A forecast cannot see the view that will be used to score it. Reset the relative origin at any change of world, including a change inside a long chunk. Check replacement of later frames, absence of geometry leakage, first derivative and reset isolation before considering changing the convention.

## Result

Integrating just the intervening steps gave a slightly better *local* displacement. At four steps, mean horizontal error with the impaired instrument was 73.86 mm compared with 77.90 mm for the corrected poses. On the exact instrument it was effectively zero against 15.20 mm. The orientational differences were only 0.0052° and 0.0384° respectively. [Four lags](relative.json)

In the direct [temporal intervention](near.py), the state, range, forecast, old points and uncertainty matched exactly, and the [reset and future controls](retinal_check.json) passed. G1 changed by +0.011% [−0.005, +0.026] under drift and −0.010% [−0.018, +0.0003] under accurate motion. Neither change was resolved in 24 walks. The use of four old views was left intact in both. [All effects](retinal.json)

I would leave short temporal rotations on the same estimate for now. The geometrical difference is real. In these early weights it is too small to motivate carrying another trajectory for those four views. This does not answer whether a later learner would use more precise short displacements.
