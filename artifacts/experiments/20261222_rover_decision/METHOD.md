# Reproduce the rover feasibility measurements

The scripts are isolated from the working agent. All rover physics used MuJoCo 4.1.0, Python 3.12.12 and NumPy 2.5.5 in the earlier simulator environment, with low-priority CPU tasks. Project Python was used for reporting and video composition. The same [scouting generator](../20261216_simulator_scouting/scene.py) is imported directly, SHA-256 72413770eb3f898b7c213a83d6de8c9eb126a8919890c1441a1a3e34b7cc2722. The default project environment had a different MuJoCo. An initial drive sanity check used that installation. Use the simulator environment for all reported dynamics. No installations or training changes were needed.

[Initial plan](PLAN.md) · [Traction](DRIVE_LOCK.md) · [Live comparison](LIVE.md) · [Pre-contact](ROUTES.md). These are local working protocols, written before their respective simulations with follow-ups identified, committed as a bundle after running. They are not an external preregistration. All layout IDs in the new rover study refer to procedural simulation seeds. There is no consumption of the project's FINAL split.

From the project root, on a machine with the original two environments, Xvfb, ffmpeg, Mesa software rendering and Noto Sans:

```bash
set -eu
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export MUJOCO_GL=glfw LIBGL_ALWAYS_SOFTWARE=true LP_NUM_THREADS=2 PYGLFW_LIBRARY_VARIANT=x11 XDG_SESSION_TYPE=x11
unset WAYLAND_DISPLAY
mj="$HOME/.cache/sims/mujoco-venv/bin/python"
py="$PWD/.venv/bin/python"
cd artifacts/experiments/20261222_rover_decision
mkdir -p run
"$mj" drive.py
"$mj" inset.py
"$mj" geometry.py
"$mj" mast.py
"$mj" traction.py
for i in 0 1 2; do "$mj" live.py "$i"; done
"$mj" live.py
"$mj" triggers.py
for i in 0 1 2; do "$mj" routes.py "$i"; done
"$mj" routes.py
"$mj" calibrate.py build
for i in 0 1 2; do "$mj" calibrate.py "$i"; done
"$mj" calibrate.py grade
xvfb-run -n 157 -a -s "-screen 0 640x480x24 -nolisten tcp" "$mj" camera.py
xvfb-run -n 157 -a -s "-screen 0 640x480x24 -nolisten tcp" "$mj" shoot.py
"$py" movie.py
"$py" craftax.py
"$py" audit.py
ffmpeg -v error -i home.mp4 -f null -
```

Use an empty scratch directory named run for a new generation. The route shards can resume already completed sites. Data from incomplete launches are excluded. A first unsharded live comparison was interrupted, so I ran three disjoint shards in full. The first segmentation attempt put both the reference and the control pad in an invisible render group. It was discarded and all cases were rerun with a verified visible group and a separate hidden option. The video uses the original scene unchanged. Its chase camera is a spectator view. The true-position charts are evaluator overlays. Alternate half-ticks are independent ten-physics-step branches from the same actual states. The recording checks every decision pose against the archived trajectory. Shorter trials hold their last frame and stop their clocks. The clip includes one second of lead and three seconds for the summary.

The visual chart reads the original local untracked S1 results in artifacts/saccade_ap1/p1_world1/s1/results.json. Its extracted sufficient statistics and checkpoint identifier are included in [craftax.json](craftax.json). The scoring contract and empty-store override are in saccade/design/AP1_S1.md and saccade/eval/ap1_replay.py at commit b9046ff5. Current canonical code has changed. [The earlier experiment](../20261216_s1_dissection/RESULTS.md) documents the other controls. The rover checks can be reproduced without a trained agent. The runtime claim in the decision document is a previous Craftax estimate, not a rover benchmark.

## Scoring notes

* Unmodified map mission. The rover starts settled, pointing approximately along +x. Commands in wheel radians per second are straight, two arcs and two pivots. Controllers know waypoint coordinates relative to start. Perfect heading means incremental planar yaw. The calibration uses the same steering function as the baseline with the tighter internal threshold. The noisy position proxy and the drift example are illustrative. The registered sensor baselines use neither an obstacle planner nor visual odometry. Their failures do not imply an impossibility.
* Geometry. One central static ray per image cell, every third instructor observation. Measure exact target cell with FoV, identity, occlusion and 2 cm range consistency checks. Retain only co-visible surface hits. The plane is a level approximation at nominal lens height with a finite far fallback. Quantized source ranges use their nearest log bin in [0.12,60] m. Range sensitivity followed the shift and flat-ground tests and reproduced the original counts exactly. Neither ranges nor true poses become inputs to Saccade.
* Traction. Body means ideal distance along the initial heading. The alternative is the mean encoder travel. Each duration in the braking grid starts at the same state with the same constant forward command followed by one second of braking. The rows are counterfactual actions, not independent trials. Compare longitudinal error to 0.8 m and separately report the Euclidean endpoint checks in the JSON. Both stronger conditional selectors fit on development layouts only. One selects a duration, one chooses the threshold and waits for current progress to cross it. They share five 100 ms intervals before committing. A zero prior weight is allowed. The wrong-history control cyclically permutes prior evidence within map and friction triplet. The route test instead swaps the two prior sides. There are no auxiliary memory targets in a learned agent.
* Layout-level intervals use paired bootstrap counts or means over the procedural seeds, averaging interventions before resampling. The independent recount uses a second resampling seed. Slight differences in the interval endpoints are expected. No interval here covers variation across independently trained Saccade policies. A single-seed terrain or single threshold should not be reported as the population.
* The current checks deliberately do not cover electronics, deformable terrain, suspension calibration, actuator heating, real sensor synchronization, real-life power budgets or transfer to a physical robot.
