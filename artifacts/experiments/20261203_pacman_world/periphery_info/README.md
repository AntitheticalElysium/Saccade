# What the 3 × 3 periphery input keeps of Pac-Man (12-03, model-free)

The periphery's input is `Perception.forward`'s: each 32 px cell is average-pooled to 3 × 3 and rounded to whole
intensity levels. Its pooling regions are [0, 11), [10, 22) and [21, 32) px. To the human eye, pellets and score digits
vanish at this acuity (`../sheets`). In information terms they don't.

- **Pellets** (`pellets.py`; corpus game 0, frame 300; 385 pellet centres):
  - A pellet is anti-aliased: one (255, 184, 174) pixel, four at half intensity and four at a quarter.
  - Erasing one pellet changes the cell's periphery input by 5–17 levels (median 8). None of the 385 is invisible.
  - **What's ambiguous:** the pooling regions hold one or two pellet centres each (94 and 96 regions). The count is
    visible; only *which* of two pellets was eaten can be ambiguous. Pac-Man's path usually resolves that.
- **The score** (`score.py`; 9 games including the 6 highest-scoring, 73,104 frames):
  - 2,787 distinct scores give 16,700 distinct views of the top cell row (the score line).
  - 38 views are shared by more than one score. They aren't inspected yet; the groups suggest frames whose score line
    doesn't show the score.
  - So the periphery input determines the score in nearly every frame.

**What this means:**
- **Whether the eye has a job in this world is up to the learned code,** not the optics. The 16-number periphery code
  (effective rank 4.9 in P1.5 on Craftax) may or may not keep these faint, noise-free steps.
- **The paired credit can't pay for pellets or the score.** It compares a sharp crop with the same window at the
  periphery's acuity, and that blurred crop still carries them. It would pay only for within-region detail.
- **Reproduce:**
  `JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES='' PYTHONPATH=$PWD .venv/bin/python artifacts/experiments/20261203_pacman_world/periphery_info/{pellets,score}.py`
