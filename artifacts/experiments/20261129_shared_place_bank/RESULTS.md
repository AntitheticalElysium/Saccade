# Direct place-addressed T3 values with shared covariance

## What was tested

The original 34-episode, 2,080-request update-3,000 T3 panel. All native
arrays reproduce bit for bit. The probe uses HaSH's frozen 2,048-unit sparse
features of each learned place address, unit-weight writes, and the same
five-step delay as native T3. Every calibrated cell writes. Each write
concatenates the eight actual 16-channel T3 value projections in their
trained bases. One inverse covariance and eight value matrices store the
result. A target cell queries the current weights at its learned place
address. There is no donor index or read-time alignment in this path.

The intervention supplies test-frame world-cell values to the frozen T3
reader. Native T3 still generates the hidden values and earlier context.
The other slots stay native. The replay therefore establishes what the
direct spatial bank can supply, with a fixed writer and reader. Joint
training and owning the context pass remain separate tests.

With a common key, weight and regularizer, the ridge inverse depends
only on those terms. The stacked right-hand sides are independent across
output channels. The FP64 check comparing one shared system against
eight solves gives exactly equal reads, key-gradient relative error
`2.22e-13`, value-gradient error zero and shared-weight-gradient error
`1.90e-11`. This is exact sharing under the stated conditions. It would
change T3's existing layer-specific key and weight policies.

## Readout

Paired episode intervals, frozen direct bank versus the native T3 read
on the same denoiser. Lower denoising error is better.

| Group | Direct world-addressed read vs native T3 |
|---|---:|
| Unwritten pose, archived | **−27.56% [−32.13, −23.59]** |
| Unwritten pose, archived at pure noise | **−25.71% [−31.45, −21.32]** |
| Written pose, archived | +7.66% [+4.49, +10.61] |
| All archived | −16.51% [−20.24, −13.53] |
| New-cell group | **+143.94% [+111.74, +180.07]** |
| Previous view, still / moved | +18.66% / +28.93% |
| Full | **+29.46% [+20.07, +41.95]** |

Shifted-view error improves in all 32 episodes that contain those cells.
Full loss worsens in 33 of 34, with a median +26.73%. Decomposing the full
change by disjoint loss groups, new cells add 12.95 percentage points,
previously visible cells add 13.73, and glimpses add 4.24. Archived and
recent returns together remove 1.46 points. Serving only the new-cell
failure would leave a substantial regression on recent context.

This demonstrates that a compact directly addressed bank can bring
useful learned T3 values to another viewpoint. The unconditional spatial
read is much worse as a whole. Whether a learned reader can suppress
inappropriate reads, and joint learning can make the stored values
consistent across view, lighting and time, is still open. This probe
does not isolate stale values from reader mismatch or address uncertainty.

## Current costs

Four updates per matched HaSH configuration. The table averages the last
three. This is the final coarse-only bank with all 62 writes, rather than
the earlier 16-write probe. Times include the full P1.5 update.

| Chunk | Native P1.5 | Final HaSH | Difference |
|---|---:|---:|---:|
| 64 steps, 16 streams | 2.31 s | 7.03 s | +4.72 s |
| 256 steps, 16 streams | 9.05 s | 29.99 s | +20.94 s |

At the two native phases of 12,500 and 3,125 updates, this projects to
**+34.57 h**, on a timing baseline of 15.89 h. The full 3,000-update
HaSH run actually averaged 7.10 s/update at 64 steps.

The shared 128-channel bank measured here takes **4.75 ms per stream-frame**
to write and read in the frozen replay, averaging warmed microbatches.
That is **33.76 h of isolated forward bank work per 25.6M frames** at this
shape. The timing excludes clean-context generation, payload gradients
and integration with joint training. It is not a predicted end-to-end
training time. The reference shared state stores one FP64 2,048 × 2,048
matrix (32 MiB) and one FP32 2,048 × 128 output matrix (1 MiB) per stream.
Sharing saves the other seven covariance matrices of a naive hybrid.
The final HaSH run already had one covariance, so its all-cell update
cost remains a relevant comparison.

## Reproduce

```bash
LOC_DEVICE=cpu JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 \
  .venv/bin/python -m artifacts.experiments.20261129_shared_place_bank.probe parity

export MAMBA_DETERMINISTIC=1 LOC_DEVICE=cuda JAX_PLATFORMS=cpu OMP_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
.venv/bin/python -m artifacts.experiments.20261129_shared_place_bank.probe replay
.venv/bin/python -m artifacts.experiments.20261129_shared_place_bank.probe cost
```
