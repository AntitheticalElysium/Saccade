"""The 11-24 stage B without its outages (11-26, diagnosis; the user: "if needed, diagnose further"). Reading 1's
shortfall follows the trained denoiser (swap_check.py), and the motion input is not its cause (no_motion_stage_b.py:
+0.435 / +0.368, inside the "does not recover" bars). Two explanations remain for the 11-24 denoiser's stronger read:
- its training withheld the sense on 21.8% of frames (outages: drifting positions, 1,705 corrections, a varying
  uncertainty feature); every run since had the sense always present;
- the trajectory (two runs of identical code already differ at update 100, commit b4a1c11f) or another difference
  between the 11-24 code and this one.

Claim: training under outages made the read use memory more.
Competing explanation: the 11-24 trajectory or code, not the outages.
Separating arm: the 11-24 code itself (commit 9f70d3de, run as run_v9e.sh ran it: parts location_v2.pt = the ninth
stage A, 4 micro-batches of 4 streams), with its outage schedule replaced by none (the sense always present, as in
the current design). Reading 1 is the 11-24 code's own reading 1 at 2,000 updates.
Bars, fixed before results, on reading 1's surprising revisit gain (same panel, draws and seeds):
- the outages are the cause: 2-16 <= +0.460 and 17-64 <= +0.380 (the current recipe's upper bounds);
- not the outages: 2-16 >= +0.495 and 17-64 >= +0.467 (the 11-24 run's lower bounds); the trajectory or the code
  then stays open;
- anything else is unresolved.
Outputs go to run_1124_no_outage/ (checkpoints, train_log.json, eval_2000.json); nothing committed is touched.

    MAMBA_DETERMINISTIC=1 LOC_DEVICE=cuda JAX_PLATFORMS=cpu PYTHONPATH=$PWD:<oldloc package dir> .venv/bin/python \
        artifacts/experiments/20261125_place_memory/no_outage_1124.py [train | reading1]
"""
import importlib, os, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "20261124_learned_location" / "run"
OUT = HERE / "run_1124_no_outage"
os.environ["LOC_PARTS"] = str(OLD / "location_v2.pt")                # the parts the 11-24 run trained on
os.environ["STAGEB_MICRO"] = "4"                                       # as run_v9e.sh
OW = importlib.import_module("oldloc.world")                           # the 11-24 code at 9f70d3de
LOC = OW.LOC
OUT.mkdir(exist_ok=True)
LOC.RUN = OW.RUN = OW.HERE = OUT                                       # checkpoints, the log and reading 1's json
LOC.outage_mask = lambda T, rng: np.zeros(T + 1, bool)                # the sense always present

if __name__ == "__main__":
    {"train": lambda: OW.train(), "reading1": lambda: OW.reading1(2000)}[sys.argv[1]]()
