# AP1.7 pilot · reproduction and provenance

Use the repository root and its existing virtual environment on the original workstation. The experimental package lives alongside AP1.6. The archived implementation of AP1.6 and the production package are unchanged. No changes to installed libraries. There are several modules called saccade in this checkout. Always use the wrapper, which puts the pinned build first. GPU calls require an idle card. The runs here are individual bounded foreground jobs. The training service was manually started, never scheduled. No AW1 or full AP1.7 training is part of this procedure.

## Historical path

- Plan ae80ee80. Pilot implementation 2b2c979f. The parent data store is `artifacts/maze_v2`. The experimental package and accelerated code are loaded from the tracked December 27 and 28 sources. All input and implementation hashes that govern resume are inside the checkpoints.
- Before the real run, the original CPU audit, TRAIN-only probes, dummy response tests and two-process recovery measurement were run. [Method](METHOD.md) and [scoring contract](PANELS.md) include the checks and changes. Only the first 2,500 updates are supported. The original pilot used `train17.py pilot` at the original source signature. Running that historical command against the repaired source deliberately fails identity verification.
- First training unit 8d5241496e76414ebd4290d86d614d39 stopped in the first uncommitted update at step 529. [Sampler audit](sampler.json), [narrow recovery](recovery17.py), repair 1cd5bb1c, second invocation 2f3d5030a4b042d7bbb842b8940985a8. Under the same 11 GiB service memory cap and no restart policy, `recovery17.py continue` reopened step 500 and completed through 2,500. It cannot start a new pilot or extend the interval. [The original 28 replayed rows](replayed.json) match the recovered trace except costs. The two training segments belong to the same fit. New weight draws, split changes and optimizer resets were excluded.
- Use the corrected sampler for any independent reproduction. In a **separate empty checkout** with the same input files, the equivalent fresh run uses the pinned `train17.py` with the corrected hash from `recovery.json` in the local launch record in that checkout only. The arithmetic change has no effect up to the first invalid draw. The host should be checked for memory, storage and GPU availability first. A separate fit has not been made.
- The live state `run/pilot/latest.pt` and the five small snapshots are local, excluded from git. [Training receipt](training.json) records their identifiers, frame counts and the equality of the stream state at the endpoint. [Training trajectory](trajectory.csv) includes every update. No absolute world state is fed to the student, and only the recovery checkpoint contains the independent supervision ledger.

## Checks and scoring

Set the path below in a shell. Each command uses the GPU or CPU as indicated. A completed replay or visual output can be inspected again without refitting Saccade. Existing output files are reused on identical checkpoints. The shadow eye has a separate set of outputs. Colour decoders are fitted only for measurement, on monitor worlds, and never update either model. Run the CPU checks first.

```sh
a=artifacts/experiments/20261230_ap17
bash "$a/run.sh" cpu audit17.py
bash "$a/run.sh" cpu test_judges17.py
bash "$a/run.sh" cpu test_reports17.py
bash "$a/run.sh" cpu score17.py verify
bash "$a/run.sh" cpu training_read.py
bash "$a/run.sh" cpu sanity17.py
```

The checked-in selection uses the existing 96 DEV trajectories, the frozen panel from December 23 and earlier visibility labels and depth samples. The intervention masks came from `pairs17.py`. The matching files are checked by hash. The diagnostic uses the last eligible time per disappearance and object pair to limit repeated observations. The pilot's direct data access excludes all of these labels.

```sh
bash "$a/run.sh" gpu replay17.py 2500 all
bash "$a/run.sh" cpu score17.py 2500
bash "$a/run.sh" cpu verify_scores.py
bash "$a/run.sh" cpu detail17.py 2500
bash "$a/run.sh" cpu horizon17.py 2500
bash "$a/run.sh" cpu precision17.py
```

For each earlier date 250, 750, 1250 and 1875, run the following with the appropriate update in `u`. The earlier measurements are exploratory, never used to move the endpoint.

```sh
u=250
bash "$a/run.sh" gpu replay17.py "$u" poor
bash "$a/run.sh" cpu score17.py "$u" poor
bash "$a/run.sh" cpu horizon17.py "$u" poor
```

The archived AP1.6 one-tenth checkpoint is `artifacts/saccade_ap16_maze/p1_world1/ckpt_01.pt`. The complete historical loader state for comparing experiences is `whole_01.pt`.

```sh
bash "$a/run.sh" gpu pictures17.py parent,poor,clean,good
bash "$a/run.sh" cpu pic_scores17.py
bash "$a/run.sh" gpu looktest17.py 96
bash "$a/run.sh" cpu looktest17.py grade
```

The official visual panel, contact metadata, and precomputed eligibility and pair labels are local data assets. The recorded poses and identities are used only in the corresponding scoring controls. The main quantitative reports are JSON, with the paired resampling unit a maze and 6,000 replicates. Avoid treating the number of frames as the number of independent trials.

Supplementary analyses of existing readouts, followed by the frozen availability test. No new learner. See [PANELS.md](PANELS.md) for the timing, controls and limits.

```sh
bash "$a/run.sh" cpu pair_audit17.py
bash "$a/run.sh" cpu channels17.py
bash "$a/run.sh" cpu pressure17.py
bash "$a/run.sh" gpu offers17.py collect
bash "$a/run.sh" cpu offers17.py grade
```

The four earlier readouts were actually batched in one process with `development17.py read` on GPU and `development17.py grade` on CPU. This avoids repeatedly loading the pinned package and yields the same named reports.

### Portable numbers

[by_maze.csv](by_maze.csv) contains compact contributions to the estimates, with one row per independently sampled maze. Each quantity has a `_sum` and a `_n` column. Sum the first and divide by the sum of the second. Do not average across all columns indiscriminately. In paired resampling use the same sampled maze indices for both sides, including their counts. [portable17.py](portable17.py) checks the export against the reported primary, visual and eye estimates. The `head_m` columns give mean translation errors by age. `step_m` uses accumulated readings. `poor` is the intact primary arm, `off` silences the three Mamba reads, `moments` leaves them the whole-moment candidates and `shuffle` scrambles the binding of their visual bundles. `head_deg` is absolute angle error. `rev` is the reduction of hidden-pair distance error, with a positive number favouring the later belief. `right` and `wrong` are the probabilities of a reward on the two kinds of first contact. The image columns use the selected uniform or surface panel. For `eye`, `normal` is the intact candidate, `off` silences that candidate's direct memory read, and `shuffle` breaks key to value binding. The original checkpoint and per-observation recordings stay on the research workstation.

From a copy of the repository without the original weights, use `python3 verify_public.py` inside this directory. It checks 149 reported quantities against the per-maze contributions, plus the number of training records and selected control receipts, with only the Python standard library. It cannot rerun the model or re-create the hidden observation masks.
