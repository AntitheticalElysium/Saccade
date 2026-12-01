"""Stage B on the fixed training path (11-26, diagnosis). Training's StreamBatch reset the location code of lanes not
stepping (about one reset per 240 frames per lane; reset_check.py), so the world was trained on memories whose older
sightings came back at the wrong place. Fixed in PlaceMemory.predict (the active mask).

Claim: the reset fault is why this code's world reads memory less than the 11-24 code's.
Competing explanation: the fault is real but is not the cause (another difference in this code's training remains).
Separating arm: stage B's recipe exactly (config.yaml: the read and the motion input, the same memory, streams,
schedule and micro-batches) on the fixed code, then reading 1 (same panel, draws and seeds).
Bars, fixed before results, on reading 1's surprising revisit gain:
- recovers (the fault was the cause): 2-16 >= +0.495 and 17-64 >= +0.467 (the 11-24 code's lower bounds);
- does not recover (something else remains): 2-16 <= +0.460 and 17-64 <= +0.380 (the faulty runs' upper bounds);
- anything else is unresolved (a partial cause).
Then reading 4 (dreams and the motion-use check, the PLAN's bars), whose stage B numbers were also trained under the
fault. Outputs go to run_fixed/ (checkpoints, train_log.json, eval_2000.json, dream_2000.json); nothing committed is
touched.

    MAMBA_DETERMINISTIC=1 LOC_DEVICE=cuda JAX_PLATFORMS=cpu PYTHONPATH=$PWD .venv/bin/python \
        artifacts/experiments/20261125_place_memory/fixed_stage_b.py [train | reading1 | reading4]
"""
import importlib, sys

W = importlib.import_module("artifacts.experiments.20261125_place_memory.world")
OUT = W.HERE / "run_fixed"
W.RUN, W.HERE = OUT, OUT                                              # checkpoints, the log and reading 1's json

if __name__ == "__main__":
    {"train": lambda: W.train(), "reading1": lambda: W.reading1(2000), "reading4": lambda: W.reading4(2000)}[sys.argv[1]]()
