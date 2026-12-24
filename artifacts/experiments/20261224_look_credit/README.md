# A look's later worth, estimated for free

`credit.py` compares, for the finished maze world, an estimate that a training step nearly makes already with the measurement it would replace. What it means for the eye is in [the design](../20261224_maze_motor/DESIGN.md), section 5; the printed results are in `credit.txt` (first four lines: all later places, last four: places out of view for 65 steps or more).

**A first form was dropped.** It took away only the part a glimpse *adds* to the stored values. A glimpse also changes how the rest of the frame is understood before it is stored, so that was not the look's contribution (it even came out slightly harmful). Swapping one look for another is what the eye chooses between.
