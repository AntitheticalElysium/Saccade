"""Phase 1. The only process-local model changes install the previously fitted place read."""

from pathlib import Path
import numpy as np
import json
from importlib import import_module as module
import torch
from saccade import model as M, train as T, data as D
from saccade.eval import s1 as S, ap1 as EV, ap1_replay as RR, ap1_metrics as AM
from craftax.craftax_classic.constants import BlockType

R = module("artifacts.experiments.20261217_learned_place_read.readscore")
ROOT = Path(__file__).resolve().parent
RUN = ROOT / "run"
READ = ROOT.parent / "20261217_learned_place_read/run"
CK = T.ROOT / "artifacts/saccade_ap1/p1_world1/ckpt_10.pt"
K = 32
SEED = 171228
DEV = torch.device("cuda")


def info(*args):
    print(*args, flush=True)


def npz(name):
    return dict(np.load(RUN / (name + ".npz")))


def save(name, **kw):
    p = RUN / (name + ".part.npz")
    np.savez(p, **kw)
    p.replace(RUN / (name + ".npz"))


def report(name, v):
    p = ROOT / (name + ".tmp")
    p.write_text(json.dumps(v, indent=1, allow_nan=False, default=lambda t: t.tolist()) + "\n")
    p.replace(ROOT / (name + ".json"))


def cohort():
    return dict(np.load(S.LABELS / "s0_dev_labels.npz"))


def samples():
    return np.load(READ / "s1/results.samples.npz")


def name(k):
    return BlockType(int(k)).name


def space():
    status = int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0])
    if status < 6 * 1024**2:
        raise MemoryError(f"low available host memory {status}")


def setup():
    torch.cuda.set_per_process_memory_fraction(0.72)
    ck = torch.load(CK, map_location="cpu", weights_only=False, mmap=True)
    m = M.M0(ck["cfg"]).to(DEV)
    m.load_state_dict(ck["model"])
    m.eval().requires_grad_(False)
    coef = torch.load(READ / "coef.pt", map_location="cpu", weights_only=False)["coef"].tolist()
    R.install(m, coef).requires_grad_(False)
    ev = EV.Evaluation(ck, RUN / "unused", True, DEV)
    ev.eye = ev.rollout(m)
    assert ev.version == 3521
    return m, ev


def reader(device):
    return S.load_reader(READ / "s1/results.reader.pt", CK, device)


__all__ = ["M", "T", "D", "S", "EV", "RR", "AM", "np", "torch"]
