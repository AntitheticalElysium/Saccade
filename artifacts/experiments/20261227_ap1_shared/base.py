"""Pin the reviewed arm and the optimized operations on this host. No production imports."""

import sys, hashlib, json
from pathlib import Path

HERE = Path(__file__).resolve().parent
DIR = HERE.parent / "20261226_query_speed"
PARENT = HERE.parent / "20261225_grown_together"
WORLD = "craftax"
MAZE = False
ROOT = HERE.parents[2]
PACKAGE = HERE / "arm" / "craftax" / "saccade"
assert (HERE / "package.json").exists()
EXPECTED = json.loads((HERE / "package.json").read_text())
for name, digest in EXPECTED.items():
    assert hashlib.sha256((PACKAGE / name).read_bytes()).hexdigest() == digest, name
sys.path[:0] = [str(PACKAGE.parent), str(DIR), str(PARENT)]
import torch
from saccade import train as TR, model as M, data as D, asking as AS, motor as MO, fused as FU

assert M.__file__ == str(PACKAGE / "model.py")
from variants import install

BASE = ROOT / "artifacts/saccade_ap1_shared_craftax/p1_world1"
FAST = "bmm+record+rng+dual+shadow+speed+spatial+stride+form"


def configuration(mode):
    cfg = TR.load_cfg()
    cfg["implementation"] = dict(arm="20261227_ap1_shared", mode=mode)
    return cfg


def provenance():
    original = TR.run_provenance

    def exactly(cfg):
        prov = original(cfg)
        paths = [HERE / x for x in ["build.py", "base.py", "runner.py", "package.json"]]
        paths.extend(
            DIR / x
            for x in [
                "variants.py",
                "form.py",
                "spatial.py",
                "temporal.py",
                "tuning.py",
                "rotating.py",
                "tune_craftax.json",
                "shadow.py",
                "refresh.py",
            ]
        )
        prov["source_sha256"].update({str(p.relative_to(ROOT)): TR.file_sha256(p) for p in paths})
        return prov

    TR.run_provenance = exactly


__all__ = [
    "HERE",
    "BASE",
    "FAST",
    "DIR",
    "PARENT",
    "ROOT",
    "WORLD",
    "MAZE",
    "M",
    "TR",
    "D",
    "MO",
    "AS",
    "FU",
    "torch",
    "install",
    "configuration",
    "provenance",
]
