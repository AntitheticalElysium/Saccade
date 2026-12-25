"""Stage B corpus (PLAN.md): Phase 2's collect.py and encode.py and Phase 3's prep.py, unchanged except for exact,
asserted source replacements: the batches (28-40: keys 21826010 + g and rule seeds 21827010 + g, Phase 2's scheme, never
used; 0-27 exist), the law set drawn for the varied half (demand.json's selection, values from the tested grids,
floats kept), the output folders, and every earlier batch's map hash pre-loaded so a repeated map fails.

    PYTHONPATH=. JAX_PLATFORMS=cpu python corpus.py collect      # CPU (JAX)
    PYTHONPATH=. python corpus.py encode                          # GPU, waits for each collected batch
    PYTHONPATH=. JAX_PLATFORMS=cpu python corpus.py crops
"""

import inspect
import json
import sys
import time
import types
from importlib import import_module
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
EXP = ROOT / "artifacts/experiments"
DATA = Path.home() / ".cache/saccade_runs/20261220_law_demand/data"
CROPS = Path.home() / ".cache/saccade_runs/20261220_law_demand/crops"
BATCHES = list(range(28, 41))
TRAIN, TEST = BATCHES[:9], BATCHES[9:]
LAWSET = json.loads((HERE / "demand.json").read_text())["selection"]["laws"]


def known():
    folders = [EXP / "20261218_phase2/run", Path.home() / ".cache/saccade_runs/20261218_request_context/data",
               EXP / "20261219_phase4/run", EXP / "20261219_phase4_sword/run", EXP / "20261220_joint_init/run"]
    hashes = set()
    for f in folders:
        for b in f.glob("batch*.json"):
            hashes.update(json.loads(b.read_text())["hashes"])
    assert len(hashes) == 28 * 24, len(hashes)                           # batches 0-27, all distinct
    return hashes


def patched(name, edits, extra):
    mod = import_module(name)
    src = inspect.getsource(mod)
    for old, new in edits:
        assert src.count(old) == 1, (name, old, src.count(old))
        src = src.replace(old, new)
    out = types.ModuleType(name + "_law_demand")
    out.__dict__.update(__file__=mod.__file__, __name__=name + "_law_demand", **extra)
    exec(compile(src, mod.__file__, "exec"), out.__dict__)
    return out


def collect():
    DATA.mkdir(parents=True, exist_ok=True)
    C = patched("artifacts.experiments.20261218_phase2.collect", [
        ("    for g in range(9):", "    for g in BATCHES:"),
        ('{k: int(gen.choice(old.R.GRID[k])) for k in ("water_drink", "cow_food", "plant_food")}',
         "{k: gen.choice(old.R.GRID[k]).item() for k in LAWSET}"),
        ("    seen = set()", "    seen = set(KNOWN)"),
    ], dict(BATCHES=BATCHES, LAWSET=LAWSET, KNOWN=known()))
    C.RUN = DATA
    C.main(False)


def encode():
    E = patched("artifacts.experiments.20261218_phase2.encode", [
        ("    for i in range(9):", "    for i in BATCHES:"),
    ], dict(BATCHES=BATCHES))
    E.RUN = DATA
    E.addresses = lambda mem: None                                       # Phase 2's calibration.npz; never rewrite it
    E.ROOT = EXP / "20261218_phase2"
    orig = E.batch

    def batch(m, eye, g, smoke):                                         # free the frames once encoded (disk)
        orig(m, eye, g, smoke)
        if not smoke and (DATA / f"enc{g}.json").exists():
            (DATA / f"rgb{g}.npy").unlink()
    E.batch = batch
    E.main()


def crops():
    CROPS.mkdir(parents=True, exist_ok=True)
    Pp = import_module("artifacts.experiments.20261218_memory_in_belief.prep")
    Pp.D.DATA, Pp.OUT = DATA, CROPS
    for g in BATCHES:
        while not (DATA / f"enc{g}.json").exists():
            time.sleep(10)
        Pp.batch(g)


if __name__ == "__main__":
    {"collect": collect, "encode": encode, "crops": crops}[sys.argv[1]]()
