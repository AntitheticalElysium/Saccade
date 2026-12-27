"""AP1.6's package with Codex's faster operations (20261226_query_speed), as its own Craftax AP1 ran them (20261227_ap1_shared/base.py), plus the one made for a camera (`points`). Codex's files ask this module for these
names, so it must be imported first."""
import hashlib, json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DIR, PARENT, ROOT = HERE.parent / "20261226_query_speed", HERE.parent / "20261225_grown_together", HERE.parents[2]
WORLD, MAZE, PACKAGE = "maze", True, HERE / "arm/maze/saccade"
for name, digest in json.loads((HERE / "package.json").read_text()).items():
    assert hashlib.sha256((PACKAGE / name).read_bytes()).hexdigest() == digest, f"{name} is not the file that was built"
sys.path[:0] = [str(PACKAGE.parent), str(DIR), str(PARENT)]
import torch
from saccade import asking as AS, data as D, fused as FU, model as M, motor as MO, train as TR

assert M.__file__ == str(PACKAGE / "model.py")
from variants import install

BASE = ROOT / "artifacts/saccade_ap16_maze/p1_world1"
FAST = "bmm+record+rng+dual+shadow+speed+spatial+stride+form+points+refresh"      # (refresh: in blocks of 256 steps, what Mamba may ask is renewed every 64)
FILES = ("variants", "form", "spatial", "temporal", "tuning", "rotating", "shadow", "refresh", "projection")


def configuration(mode=FAST):
    cfg = TR.load_cfg()
    cfg["implementation"] = dict(arm=HERE.name, mode=mode)
    return cfg


def provenance():
    """The run's identity covers these files too: it goes on only with the very code that it began with."""
    before = TR.run_provenance

    def whole(cfg):
        got = before(cfg)
        paths = [HERE / n for n in ("build.py", "base.py", "run.py", "package.json")] + [DIR / f"{n}.py" for n in FILES] + [DIR / f"tune_{WORLD}.json"]
        got["source_sha256"].update({str(p.relative_to(ROOT)): TR.file_sha256(p) for p in paths})
        return got
    TR.run_provenance = whole
