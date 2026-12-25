# How to reproduce the research

All patches are confined to an experiment process. The previous [Phase 5 study](../20261221_phase5/METHOD.md), its untracked run directory and the AP1 world 1 corpus, trained state and checkpoints are prerequisites. The machine has a 6 GiB RTX 3060 laptop GPU, 32 GiB RAM and no swap. These runs used the existing project environment with PyTorch 2.13.0+cu130 and Triton 3.7.1. No new dependency was required.

## Evidence, scope and implementation

1. [reset.py](reset.py) counts the exact offset cohorts and tests initial visual registration. [occupancy.py](occupancy.py) reads block type at the true home for grading. The table offsets are the frozen learned-camera calibration. [reloc.py](reloc.py), [abstain.py](abstain.py) and [sequence.py](sequence.py) fit and assess translation using only within-life sensed motion for teaching. [origin_read.py](origin_read.py) changes correspondence at fixed inference weights. No marker enters the learned model. No new reset policy has been adopted.
2. [times_tape.py](times_tape.py) records the exact lower-state chronology. [age.py](age.py) reuses real command and percept states of the last Phase 5 learner, trains only the time score, and checks the native endpoint against the full original sequence. All valid transitions are scored. A first attempt batched projections across chunk boundaries, a second padded the last chunk. Both produced changes under reduced precision. Restoring original shapes gave a maximum absolute log-score error of zero. The earlier failed score exports are not used. Grouping is 24 roots in the first panel, 48 across the two later panels, same roots under each law combination. [time_control.py](time_control.py) isolates the capacity of the proposed time bases.
3. [writer.py](writer.py) uses the Phase 5 ordered scoring operation. [adapt.py](adapt.py) uses the faster non-interpolated read, same historical controller and all-world balanced training stream. [assay.py](assay.py) reconstructs context forwards in blocks of 128, retaining up to 8 previous frames (two temporal layers × four). Each actual projection is committed once. The earlier sampled targets and corruption tapes are identical across arms. The original 96 worlds are not a new validation set. [traceback_test.py](traceback_test.py) changes source contents only in private evaluation histories and scores target reads with the normal reader. It requires exact re-creation of the earlier scored predictions before accepting the additional measurements.
4. [fast.py](fast.py) uses newest-first segmented retrieval with no truncation. Ordered heads accumulate the log of remaining mass. Softmax heads normalize against a learned empty answer. The backward revisits the rows under fixed ordering. Only in-chunk keys and values need a derivative. For each earlier entry, all updates to its adjoint are summed in chronological order by a single GPU program per head. This preserves deterministic reduction and removes the many dense gradient arrays for old entries. [memory_pages.py](memory_pages.py) allocates both consumers' active projections once. Older immutable sensor and state fields move to host memory on append. Fresh keys and values keep a gradient path. The raw rows are retained. Their status is not inferred from age. Chronological lists use motion known from the replay. The future suffix of a list never affects the eligible prefix. The experiment has no production online insertion code for an unknown trajectory.
5. [bench.py](bench.py), [mix.py](mix.py) and [table.py](table.py) cover live generation of eye fixations, teaching snapshots, two gradient roles, belief access and action processing, world and pixel predictions, movement, loss balancing, backward, gradient clipping and optimizer. The gaze graph gets a private history initialized from real carry. Its speculative replay cannot add duplicate writes. The eye's four sharp candidates receive the same pre-look historical table. Age-free access is shared mathematically across the rollout, credit and training paths. The teaching subset has eight preceding observations in its life. There is no preceding-life leakage in the one-life rows of the mixed fixture. The fast table uses a lag queue, earlier lives of a persistent world are flushed on reset, and new worlds clear all entries. The explicit mixed-boundary check matched a sequential implementation to 1.05e−7. Numerical optimizations in [optimize.py](optimize.py), [layers.py](layers.py) and [compact.py](compact.py) are tested separately and jointly.
6. The first learned clock evaluation moves the query through the output projection of the clock MLP before accumulating scores. This preserves the formula, with different BF16 rounding. For speed the selected clock also interpolates a small table of the same learned network on the measured age and camera-match domain. The geometric match interval and calibration do not automatically generalize to a 3D rover. A deployment would need a checked error bound as parameters evolve. The age-free table for Mamba does not depend on this interpolation.
7. [Predeclared numerical pilot](ENGINEERING.md) and [qa.py](qa.py) compare actual 16-update trajectories in fresh processes on real RGB batches, then all 96 held histories from the first independent group for 512 observations. Scores use 24 paired roots under four conditions. Fixed looks and independently selected looks with common random numbers are scored separately, both before and after adaptation. The shared-kernel comparison is against the non-interpolated ramp writer. These are additional checks on known panels. No exact full-run equality claim.
8. The implementation operates under deterministic algorithms, a configured cuBLAS workspace, and the seven [pinned Mamba launch choices](../20261221_phase5/replay.py). One speed test disables only PyTorch's [debug filling of uninitialized allocations](https://docs.pytorch.org/docs/main/utils/deterministic.html). All valid inputs must be written before use. The tested gradients and fixations were bit-identical with and without this fill. Keep a debug-fill run in validation.

## Running the scripts

Use a clean experiment run directory when reproducing. Existing local large files are intentionally excluded from Git. The helpers skip finished work in some stages. Use one GPU job at a time, a free card and a host limit as in the recorded runs. Do not point a new trial at a live trainer or use the research loader for a deployment. The directory name reflects study start in Sydney.

```bash
D=artifacts/experiments/20261221_memory_runtime
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$D/run"
for module in reset occupancy reloc abstain sequence time_control coverage workload weigh streams input_clock boxtest; do
    CUDA_VISIBLE_DEVICES='' .venv/bin/python "$D/$module.py" || exit 1
done
CUDA_VISIBLE_DEVICES='' .venv/bin/python "$D/origin_read.py" collect
bash "$D/job.sh" origin origin_read.py
bash "$D/job.sh" tape times_tape.py
bash "$D/job.sh" timescore age.py
bash "$D/job.sh" writer writer.py
bash "$D/job.sh" kernel kernel_test.py
bash "$D/job.sh" adapt adapt.py ramp reference
bash "$D/job.sh" qual assay.py
bash "$D/job.sh" trace traceback_test.py
CUDA_VISIBLE_DEVICES='' .venv/bin/python "$D/table.py"
CUDA_VISIBLE_DEVICES='' .venv/bin/python "$D/mix.py" check
bash "$D/job.sh" whole1 bench.py whole1 --mode ramp --n 6
bash "$D/pilot.sh"
bash "$D/qualify.sh"
bash "$D/tune.sh"
bash "$D/mixrun.sh"
bash "$D/retime.sh"
bash "$D/repeat.sh"
bash "$D/confirmation.sh"
bash "$D/last.sh"
bash "$D/job.sh" reuse2 release_fast.py
bash "$D/checkswitch.sh"
for module in stagechecks timings price final_price figures verify; do
    CUDA_VISIBLE_DEVICES='' .venv/bin/python "$D/$module.py" || exit 1
done
```

The deliberately retained allocation failures are not required steps. The first resident 16 × 256 run stopped after seven updates, the initial unfixed shorter chunks also exhausted the cap as memory grew. Another run with preallocated pages but the original 32-bit record lifetime failed near the first teaching packet with eight streams per microbatch. Short groups were temporarily split four ways. The final two-way split works after shortening the lifetime of the large record allocation. The saved fit pairs and the matched root totals are independently checked in [verify.py](verify.py). [Original and revised projections](fast-price.json) are kept separate.
