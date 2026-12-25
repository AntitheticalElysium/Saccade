# Where Saccade should go next

22 December 2026 · Decision study · CPU simulations, analysis of saved S1 output, no Saccade run

**Keep the next AP1 and a bounded AW1 on Craftax Classic. Start the Earth rover in parallel.** Move the main research effort once there is a stronger task than the scout and enough infrastructure to tell why an agent failed. Do a small matched AL1 experiment in Classic if the motor reaches competence and the world gets action consequences right on the states it visits. Leave the long adaptation campaign for the rover. We do not need to complete the entire research program in Classic.

[Delivery plan](ROADMAP.md) · [Reproduction](METHOD.md) · [Scripted comparison clip](home.mp4) · [Saccade result for sharing](craftax.png)

## What we can demonstrate today

![World 1, paired place read](craftax.png)

I retrieved the S1 output of **the original trained AP1 world 1**, checkpoint 10, and checked that the four gap groups reproduce the pooled result. The scored outcome is the terrain type decoded from a one-step generated frame, on held-out episodes. The observed history, command, sensed displacement, address and sampling noise are shared. Only the current place read is replaced by the learned empty-store prior. Earlier memory effects may remain in the temporal context. The first 4,096 draws supplied this panel. Uncertainty is clustered by episode.

| Times the cell was last visible | Cells | Read intact | Current read withheld | Paired gain, points |
|---|---:|---:|---:|---:|
| Within eight steps | 238,310 | 98.22% | 97.89% | +0.33 [0.28, 0.38] |
| More than eight steps ago | 4,639 | 94.50% | 67.88% | +26.62 [25.10, 28.25] |
| At least 257 steps ago | 488 | 92.21% | 68.24% | +23.98 [20.47, 27.12] |
| Returned after a previously seen change | 310 | 67.10% | 40.65% | +26.45 [19.06, 33.76] |
| Never previously seen | 5,020 | 70.10% | 70.02% | +0.08 [−0.27, 0.42] |

The long gap and revision subsets overlap larger groups. There were 404 episodes with a return after eight steps and 55 with a gap above 256. These are observations in one trained world. The upcoming shared store, long self-fed navigation and improved decision making are separate claims. [Extracted statistics](craftax.json) · [Earlier assessment](../20261216_s1_dissection/RESULTS.md)

The closest previous [motor comparison](../20261220_aw1_campaign/RESULTS.md) measured discounted return through death or 256 commands on 640 maps. The provisional and revised motor earned 4.966 vs 4.660 for post-look only, a paired +0.306 [0.132, 0.484]. That comparison changed available computation too. Both fits shared a historical world. Only about 9–10% of trials survived to 256 commands. This is useful evidence for a motor design, with plenty of room to improve. Do not compare those numbers directly with the 10.72 baseline before aligning conditioning, return and sampling conventions.

## How ready is the rover?

[Original simulator report](../20261216_simulator_scouting/RESULTS.md) · [Scene](../20261216_simulator_scouting/scene.py)

There is a working procedural 60 × 60 m MuJoCo scene, a four-wheel skid-steer chassis, mast, wide and narrow cameras, sky, lighting, obstacles, free objects and a blue pad. The pad currently has no charging semantics. There is no mission battery, reward system, trainer-compatible stream, change protocol, reliable expert or 3D Saccade evaluation in that prototype. The new scripts add repeatable engineering tests. **All rover footage is scripted physics. No Saccade policy has driven this rover.**

![First evaluation map, all three controllers](home.png)

### Go 4 m, then come home

Five fixed wheel commands suffice to test the interface. A steering rule drives to within an estimated radius of the pad and back, with the same goals given to all controllers. Success requires first actually visiting the pad, then getting within 0.55 m of home, both within 20 s. No charging, collision penalty, dwell time or stopping precision claim. The first pass used a 0.55 m estimated stopping target. The later check tightened that target to 0.20 m, leaving physical success unchanged.

| Steering input | Original stopping target | Tighter target | Median final distance, tighter target |
|---|---:|---:|---:|
| Exact planar pose, privileged | 45/48 | — | — |
| Wheel encoders | 0/48 | 0/48 | 8.20 m |
| Wheel encoders with a fitted turning gain | 4/48 | 5/48 | 1.53 m |
| Wheel distance + ideal heading increments | 7/48 | 17/48 | 0.78 m |
| Previous + 1 Hz noisy position fixes | — | 44/48 | 0.12 m |

The wheel-only controller declared success on all 48 original attempts. Terrain and skid steering break naive wheel integration during turns. The last row uses an instrument proxy made from the true location with independent 10 cm standard deviation per coordinate. It affords a debugging ceiling. The video shows the first test terrain (1000) using the tighter target, followed by counts across all 48. [First readings](drive.json) · [Follow-up](inset.json)

**Can we reduce reliance on position fixes?** A small ridge fit estimated body translation from the most recent three intervals of commands, encoders and heading increments. It used 1,508 intervals from twelve development routes with measured simulator translation as the calibration target. With ideal incremental heading it completed 26/48 on the earlier panel. On **48 further layouts**, simple wheel distance + heading completed 17, fitted translation + heading completed **34**, and adding illustrative drift to heading reduced the fitted result to 27. Median final distance fell from 0.89 to 0.39 m. This is a cheap calibration baseline, still reliant on heading. The drift example uses +0.5°/s and 0.1° per-tick white noise. There is no hardware calibration. [Results](calibrate.json)

### What breaks in the architecture

The current location code assumes an integer address equal to frame position plus a fixed screen-cell offset. The movement head chooses among five planar displacements. The frame contains 81 non-overlapping cells and a global lighting code. Perspective, roll, pitch, parallax and occlusion change which 3D surfaces project into a cell. Replacing the simulator alone would leave these assumptions intact.

I cast rays through all 81 cell centres along the original instructor routes every third observation. Static surface points must remain projected inside the destination camera and visible by a second ray check. Frames with no co-visible samples do not contribute. The best shift gets to use the correct answer independently for each pair. The plane and range controls know camera motion exactly.

| Delay | Matched points | Best single integer image shift | Plane 0.21 m below camera | 16 log-spaced range values |
|---|---:|---:|---:|---:|
| 0.1 s | 44,554 | 65.3% | 92.3% | 92.3% |
| 0.5 s | 22,128 | 56.8% | 77.8% | 82.5% |
| 1.5 s | 9,579 | 64.6% | 69.3% | 88.1% |

At 0.5 s spanning a pivot the best shift was only 38.3%. At 1.5 s only 6.6 points remained per included pair on average, so do not read the last row as an improvement with time. The quantized-depth follow-up includes ideal range at the source. It is an engineering sensitivity, not learned accuracy or a bound on a general 3D model. [Geometry](geometry.json)

**The eye.** At initial rest 4 m from the pad, the 126² wide image contained a median 14 segmented pad pixels, the same-sized narrow view 458. At AP1's 63² sampling then 27² peripheral resolution, removing the pad changed a median seven peripheral sample sites. The narrow camera has a different location and FOV. Apparent size does not establish an advantage from learned gaze. The second lens is about 49 cm away. A commanded 45° pan moved a median 35.62°, 43.08°, 44.61° after one, two and three ticks. It cannot implement arbitrary counterfactual crops of the very same view. [Camera measurements](camera.json) · [Mast](mast.json)

The scouting joint limits were converted to radians but the position actuator control ranges are still ±170 and −60 to 45 in compiled units. The older random control sweep treats degrees as actuator commands. Use radian targets and limits for this gear before using the physical mast. Our timing and geometric controllers use zero target except the explicit radian step test. See the [MuJoCo reference](https://mujoco.readthedocs.io/en/stable/XMLreference.html).

### When does earlier experience actually help?

[Stopping protocol](DRIVE_LOCK.md) · [Stronger baseline](LIVE.md) · [Route test](ROUTES.md)

A hard-surface traction coefficient was assigned with priority over wheel friction, following the [MuJoCo contact rule](https://mujoco.readthedocs.io/en/stable/modeling.html). Appearance was unchanged. The travel tests do not simulate deformable soil. A reverse movement of 0.5 s provided a prior before an exact reset to the dock. The scored maneuver accelerated forward toward a stop 0.8 m away. There were twelve development maps and 48 evaluation maps, each crossed with three coefficients.

* Fixed live displacement threshold, using ideal motion measurements, gave 12.22 cm absolute longitudinal error. Conditioning the threshold on the previous run gave **5.80 cm**. The paired improvement was 6.42 cm [5.31, 7.54]. Giving it the wrong earlier run raised error to 20.4 cm. [Original](traction.json)
* A better live controller used the first 0.5 s of the present run to estimate the braking action. For one of 15 possible brake times, earlier evidence improved 8.13 to 8.05 cm on 48 additional maps. On three unseen friction levels it changed nothing. [Action timing](live.json)
* To check whether changing the action menu explained this, I let both rules select a threshold using the first 0.5 s and keep receiving current displacement until braking. Both scored **5.98 cm**, 132/144 within 15 cm on new maps. Both scored 8.49 cm on the new levels. The combined fit selected zero prior weight. A prior-only threshold selector was also good. [Feedback](trigger.json)

Thus real experience can help if the current controller ignores useful cues. This maneuver does not establish a need to remember beyond the current approach.

**Choose before contact.** On 48 further terrains there were two exits, forward and reverse, with a slick region on one side of the depot. Swap the slick side on each terrain. Measure a slow two-second drive in each direction from the depot, reset exactly, then choose a side for a faster trip. The two targets are virtual gates 3.5 m from home. Misses after 6 s are scored at 6.1 s. The stronger reference can use hindsight to pick the best fixed side for each map averaged over the two assignments. It can even change its mind at one of three fixed times using hindsight, which did not help it. This is a bound within that restricted set of maneuvers.

| Selector | Gates reached out of 96 | Penalized time |
|---|---:|---:|
| Always forward | 75 | 4.19 s |
| Best fixed side per layout | 87 | 3.78 s |
| Larger earlier body progress | 88 | 3.81 s |
| Larger earlier wheel travel | 92 | 3.81 s |
| Body progress assigned to the wrong side | 58 | 4.71 s |
| Perfect foresight, fastest direct side | 94 | 3.58 s |

Correctly associating body progress with side saved 0.90 s [0.64, 1.15] versus swapped evidence. It failed to beat the strong reference on time (−0.023 s saved [−0.153, +0.112]). Even wheel travel's apparent gain of five successes is unresolved by map. This one-bit choice can be solved by a tiny register. It supplies neither a decisive memory benchmark nor a test of learning by dreaming. [Results](routes.json) · [Checks](audit.json)

**Implication.** Move the costly decision farther ahead of contact, allow multiple nonadjacent patches and safe detours, and record actual energy/time cost including discovery. Test a reactive controller, an ordinary learned traction estimator, and a short memory of the last patch before training. If simple controllers nearly saturate the problem, improve the mission before scaling data collection.
