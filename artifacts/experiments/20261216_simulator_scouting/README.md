# Simulator scouting for the post-Craftax world

**Question (the user, 12-16).** After Craftax, should Saccade move to a simulated robot instead of going straight to
the real LeKiwi? If so, on which simulator (Isaac Sim for maturity and enterprise use, MuJoCo, or something else),
with what robot and what world, to demonstrate lifelong learning? "Test, don't guess."

## What the simulator has to do (fixed before the measurements)

These come from AGENT.md's stages (pretraining, watching, life) and the faculties AP1 already has.

1. **Fit beside the agent on this laptop.** RTX 3060 Laptop, 6 GB VRAM, 31 GB RAM, Ryzen 5 5600H (12 threads).
   AP1 training peaks at 3.6 GB VRAM. During life the simulator and the world model share the GPU.
2. **Corpus speed.** AP1 sampled 25.6 M frames from a corpus of 2.43 M training frames (7,672 episodes), plus
   0.75 M in monitor, DEV and FINAL; that is about 10 passes. A corpus of that size should take hours, not days:
   at least about 300 agent frames per second gives 3 M frames in under 3 hours. A frame is 0.1 s of physics plus
   the camera images.
3. **A life without resets.** One persistent world that keeps running. It must support changes while running:
   moving, adding and removing objects, day and night, without a restart.
4. **Senses Saccade can use.** An egocentric camera whose view can be redirected (a pan-tilt eye, or a crop of a
   wide view), plus proprioception and odometry, so the place memory gets a sensed displacement.
5. **Ground truth for the judges.** Object poses, segmentation and maps, as the Craftax labels give S1 today.
6. **A path onward.** To the real robot (the same embodiment in simulation and reality) and to industrial use.

## Candidates and how each is tested

The same test world, [scene.py](scene.py), runs everywhere. It is a skid-steer rover with a pan-tilt eye camera
(fovy 40) and a wide fixed camera (fovy 110). The terrain is a 60 m x 60 m procedural heightfield with 40 rocks,
12 trees, 10 pick-up items, a charging pad, a sun and a headlamp. One agent frame is 20 physics steps (10 Hz) plus
the wide camera at 128 px and the eye at 64 px.

| Stack | Physics | Camera | Script |
|---|---|---|---|
| MuJoCo 3.x/4.1 (CPU) | MuJoCo C | OpenGL via EGL | [bench_mujoco.py](bench_mujoco.py) `cpu`, `procs`, `change` |
| MuJoCo Warp 4.1 (GPU) | MJWarp, many worlds | MJWarp batch ray caster | [bench_mujoco.py](bench_mujoco.py) `warp` |
| Isaac Lab 3.0 kit-less (Newton 1.6) | MuJoCo Warp inside Newton | Newton tiled ray tracer | [bench_newton.py](bench_newton.py) |
| Isaac Lab 3.0 renderers | (Isaac Lab benchmark scene) | Newton Warp, OV RTX library | Isaac Lab `scripts/benchmarks/benchmark_renderer.py` |
| Isaac Sim 6.2 (full Kit) | PhysX | RTX | [bench_isaacsim.py](bench_isaacsim.py) |
| Genesis World 1.6 | Genesis rigid | Madrona batch renderer | [bench_genesis.py](bench_genesis.py) |
| Simulated LeKiwi (Ekumen-OS, Apache-2.0) | MuJoCo / MJWarp | OpenGL | [bench_lekiwi.py](bench_lekiwi.py) |

Environments live outside the repository, under `~/.cache/sims` (the Isaac Lab v3.0.0 clone with `.venv` for the
Newton-only path plus `ov`, and `.venv-isaacsim` for Isaac Sim 6.2; `mujoco-venv`; `genesis-venv`; the
`mujoco_menagerie` and `ekumen-lekiwi` clones). Results are in [RESULTS.md](RESULTS.md) and `run/`.
