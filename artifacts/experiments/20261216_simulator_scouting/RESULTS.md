# Simulator scouting results (12-16, this laptop)

The criteria are in [README.md](README.md). All runs used one RTX 3060 Laptop GPU with 6 GB, 31 GB of RAM and a
Ryzen 5 5600H, on Arch Linux with driver 620.85. Raw outputs are in `run/` (JSON files, logs and images).

An agent frame is 0.1 s of physics plus the camera images:
- rover scene: 20 steps of 5 ms, the wide camera at 128 px and the eye at 64 px;
- LeKiwi: 50 steps of 2 ms, physics only.

GPU memory is measured above the device's prior use.

## Throughput and footprint

| Stack | Worlds | Agent frames/s | Physics only | Render only | GPU memory |
|---|---:|---:|---:|---:|---:|
| MuJoCo 4.1, CPU + EGL, 1 process | 1 | 265 | 365 | 2,315 (wide only) | 435 MiB |
| MuJoCo, CPU + EGL, 4 / 8 / 11 processes | 4 / 8 / 11 | 1,041 / 1,702 / 1,935 | | | |
| MuJoCo Warp 4.1 | 16 | 504 | 520 | 16,368 | 257 MiB |
| MuJoCo Warp | 64 | 1,802 | 1,956 | 22,820 | 321 MiB |
| MuJoCo Warp | 256 | 4,568 | 5,765 | 22,001 | 578 MiB |
| MuJoCo Warp | 1,024 | 6,091 | 8,429 | 21,963 | 1,633 MiB |
| MuJoCo Warp, shadows on | 256 | 4,310 | 5,841 | 16,442 | 572 MiB |
| Newton 1.6 (Isaac Lab 3.0 kit-less), the same MJCF | 16 / 64 / 256 | 574 / 1,755 / 3,851 | 596 / 1,990 / 5,633 | 15,197 / 14,862 / 12,171 | 249 / 312 / 504 MiB |
| Isaac Lab 3.0 kit-less, Newton renderer, its Franka-cabinet benchmark task | 16 / 64 | 352 / 760 env steps/s | | | 590 MiB at 64 |
| Isaac Sim 6.2, RTX + PhysX, one camera at 128 px | 1 | 96 | | | 1,490 MiB (RSS 6.8 GB) |
| Genesis 1.6, Madrona batch renderer | 16 | 716 | 793 | | 4,662 MiB |
| Genesis | 256 | out of GPU memory | | | |
| Simulated LeKiwi (Ekumen-OS), MuJoCo Warp | 16 / 256 | 477 / 5,326 | | | |
| Simulated LeKiwi, MuJoCo CPU | 1 | 30x real time | | front camera 1,394-1,457 FPS | |

The Isaac Lab figures are steady state. Its first iteration (kernel compilation, 13 s at 64 environments) is
excluded, and its scene differs from the rover's.

## What works, and what does not

1. **MuJoCo and MuJoCo Warp run everything the criteria ask for on this laptop.**
   - Changes to a running world all succeed, with time and the rover's pose preserved
     ([mujoco_change.json](run/mujoco_change.json)): moving an item by writing its free joint, switching day and
     night (the sun and a headlamp), and adding a new rock in place through MjSpec and `recompile` (7 ms).
   - MuJoCo Warp sets day and night per world through a batched `light_diffuse`.
   - Its ray-cast renderer draws the textured heightfield, the objects and the headlamp cone correctly
     (`img_warp_*`). The sky is black because the skybox option is off by default.
2. **Newton imports the same MJCF and matches MuJoCo Warp.** Both use the same solver, MJWarp.
   - Two conditions apply: `force_show_colliders=True` (untyped geoms import as colliders) and graph-captured physics.
   - Its tiled camera renders the rover's view (`img_newton_wide.png`), but without the MJCF texture.
   - In Isaac Lab 3.0's own benchmark the Newton renderer runs within 0.6 GB.
3. **Isaac Sim 6.2 runs on this laptop** despite the 16 GB minimum it lists, and on Arch despite supporting only Ubuntu.
   - Headless start: 7.5-23 s once cached, and 156 s on the first RTX shader compile.
   - The MJCF import finds the rover in 1.7-3.4 s. The RTX camera runs at 96 FPS for one environment.
   - **But the import drops the heightfield, the static rocks and trees, and the lights.** The lit frame shows only
     the charging pad (`img_isaacsim_wide.png`). Terrain would have to be authored as USD.
   - Its `asset_converter` extension fails to load: `libxml2.so.2` is missing on Arch.
   - Isaac Sim's bundled camera documentation uses keyword arguments that the installed 6.2 API rejects.
4. **The OV RTX library renderer** (Isaac Lab's kit-less RTX path) **segfaults** within 3-8 s of start on this
   machine. This happens with and without the benchmark's `CUDA_VISIBLE_DEVICES`. Not resolved.
5. **Genesis 1.6** runs 16 environments at 716 frames/s, but:
   - it takes 4.7 GB of the 6 GB and builds in 142 s;
   - 256 environments exhaust the GPU;
   - its MJCF importer drops MuJoCo heightfields ("Unsupported MJCF geom type"), so the rover fell through until
     the terrain was rebuilt with Genesis's own `Terrain`.
6. **The simulated LeKiwi** (Ekumen-OS/lekiwi, Apache-2.0) drives in MuJoCo. Inverse kinematics commands give:
   - 0.095 of 0.15 m/s forward and 0.094 of 0.15 m/s sideways;
   - 0.987 of 1.0 rad/s rotation.

   It runs in MuJoCo Warp with its direction-dependent wheel friction, meshes and attached SO-ARM100. It has a front
   camera and a wrist camera.

## Readings against the criteria

- **Beside the agent.** Every stack except Genesis leaves room for AP1's 3.6 GB during life:
  - MuJoCo: 0.4 GB;
  - MuJoCo Warp and Newton: 0.25-0.6 GB;
  - Isaac Sim: 1.5 GB of VRAM and 6.8 GB of RAM.
- **Corpus speed (300 frames/s or more).** MuJoCo Warp, Newton and multi-process MuJoCo clear it by 6-20x.
  A single Isaac Sim RTX camera does not (96 frames/s, so about 9 h for 3 M frames).
- **Life without resets and changes in place.** Verified for MuJoCo; MuJoCo Warp handles per-world lighting.
- **The same file across stacks.** The MJCF loads unchanged in MuJoCo, MuJoCo Warp and Newton.
  Isaac Sim's importer loses the terrain, and Genesis's needs a native terrain.
- **Real-robot path.** A LeKiwi model already exists for MuJoCo and runs batched.
