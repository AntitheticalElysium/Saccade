"""Stage B without the motion input (11-26, diagnosis; the user: "if needed, diagnose further"). The swap check showed
reading 1's shortfall follows the trained denoiser, not the memory, and not the motion told at reading time. Two
training differences from the 11-24 run remain, with seed variation:
- this run co-trained the motion input; the 11-24 run had none;
- the 11-24 run withheld the sense on 21.8% of its frames (outages), this run never.

Claim: co-training the motion input weakened the read's use of memory.
Competing explanations: the 11-24 run's outages strengthened it; or the gap is seed variation.
Separating arm: this run's recipe exactly (same memory, streams, schedule, micro-batches), with the motion input never
reaching the world (the denoiser's conditioning is its own; the motion network gets no gradient and stays zero).
Bars, fixed before results, on reading 1's surprising revisit gain (same panel, draws and seeds):
- recovers (the motion input): 2-16 >= +0.495 and 17-64 >= +0.467 (the 11-24 run's lower bounds);
- does not recover (outages or seed): 2-16 <= +0.460 and 17-64 <= +0.380 (this run's upper bounds);
- anything else is unresolved.
Outputs go to run_no_motion/ (checkpoints, train_log.json, eval_2000.json); nothing of the committed run is touched.

    MAMBA_DETERMINISTIC=1 LOC_DEVICE=cuda JAX_PLATFORMS=cpu PYTHONPATH=$PWD .venv/bin/python \
        artifacts/experiments/20261125_place_memory/no_motion_stage_b.py [train | reading1]
"""
import importlib, sys

W = importlib.import_module("artifacts.experiments.20261125_place_memory.world")
OUT = W.HERE / "run_no_motion"
W.RUN, W.HERE = OUT, OUT                                              # checkpoints, the log and reading 1's json
_install = W.install


def install(den):
    """The read as installed, with the denoiser's own conditioning: the motion told never reaches the world."""
    _install(den)
    den.cond = type(den).cond.__get__(den)


W.install = install

if __name__ == "__main__":
    {"train": lambda: W.train(), "reading1": lambda: W.reading1(2000)}[sys.argv[1]]()
