# What a rover's memory would have to work with (22 December 2026)

Data only: no Saccade, nothing trained. The drives are Codex's scripted out-and-back routes (`20261222_rover_decision/drive.npz`, true
states), 24 maps. A 9 x 9 view of 110 degrees; rays to ground and rocks between 0.3 and 25 m.

```sh
MUJOCO_GL=egl ~/.cache/sims/mujoco-venv/bin/python -B revisit.py HEIGHT_ADDED_M DEGREES_DOWN
```

**Question 1: driving home, has the rover seen what is in view?** On the way home, for each cell on ground or rock: did an outbound view
show that surface, and from what direction?

| Wide camera | Cells already seen | Median change of viewing direction | Seen from within 45 degrees |
|---|---:|---:|---:|
| 0.2 m high (the scout) | 78% | 85 degrees | 38% |
| 0.9 m high | 68% | 27 degrees | 65% |
| 0.9 m high, tilted 20 degrees down | 77% | 39 degrees | 56% |

**Question 2: how accurate must the position be?** Each outbound sighting is stored as a 3D point (its cell's ray and true distance) and
projected into the view on the way home, with an error in the believed pose. Share that lands in the right cell (right or next cell):

| Error in position and heading | 0.2 m high | 0.9 m high | 0.9 m, tilted down |
|---|---:|---:|---:|
| 5 cm, 1 degree | 71% (97%) | 98% (100%) | 97% (100%) |
| 10 cm, 2 degrees | 42% (81%) | 82% (100%) | 76% (99%) |
| 20 cm, 3 degrees | 22% (59%) | 56% (95%) | 45% (89%) |
| 30 cm, 5 degrees | 16% (43%) | 36% (83%) | 31% (77%) |

- **Memory has plenty to recall** on a simple trip home.
- **The camera belongs on a mast.** Near the ground the same error moves a point by many more cells.
- **On a mast, 10 cm and 2 degrees is enough** if the read also looks at neighbouring cells.

**Limits:** short trips (about 10 s), one route shape, small rocks, no moving objects, the distance is known exactly, and the error is
relative between the two views. It says what is available, not what a world would learn to use.
