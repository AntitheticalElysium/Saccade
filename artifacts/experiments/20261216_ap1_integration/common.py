"""CPU reference harness. No writes outside this experiment."""

import json
from pathlib import Path
from importlib import import_module
import time as time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from saccade import model as M, train as T, data as D, gaze_rollout as GR, chooser as C, gaze_credit as GC
from saccade.eval import ap1_metrics as Q, s1 as S, gates as G

__all__ = [
    "C",
    "GC",
    "G",
    "CPU",
    "M",
    "T",
    "D",
    "Q",
    "S",
    "GR",
    "OUT",
    "Data",
    "W",
    "HERE",
    "OLD",
    "torch",
    "F",
    "np",
    "json",
    "combine",
    "ckpt",
    "make",
    "read",
    "save",
    "eye",
    "dump",
    "measure",
    "prior",
    "Prior",
    "features",
    "probability",
    "import_module",
    "time",
]

HERE = Path(__file__).resolve().parent
OUT = HERE / "run"
OUT.mkdir(exist_ok=True)
W = T.ROOT / "artifacts/saccade_ap1/p1_world1"
OLD = HERE.parent / "20261215_motion_diagnosis/run"
CPU = torch.device("cpu")
M.FunctionalMamba3.forward = import_module(
    "artifacts.experiments.20261119_increment_localization.localize"
).mamba3_cpu


def dump(name, value):
    path = HERE / (name + ".json")
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=1, allow_nan=False, default=lambda z: z.tolist()) + "\n")
    tmp.replace(path)


def read(file):
    return json.loads(Path(file).read_text())


def save(name, **data):
    path = OUT / (name + ".npz")
    tmp = path.with_suffix(".partial.npz")
    np.savez_compressed(tmp, **data)
    tmp.replace(path)


def ckpt(i):
    return torch.load(W / f"ckpt_{i:02d}.pt", map_location="cpu", weights_only=False, mmap=True)


def make(i=10):
    ck = ckpt(i)
    cfg = ck["cfg"]
    model = M.M0(cfg).eval().requires_grad_(False)
    model.load_state_dict(ck["model"])
    return model, cfg, ck["fixation_controller"]


def eye(m, c, part="candidate"):
    h = GR.LookHead(2 * m.denoiser.W)
    h.load_state_dict(c[part])
    return GR.Rollout(
        m,
        h.eval().requires_grad_(False),
        c["mean"],
        c["std"],
        torch.tensor(c["settings"]["temperature"]),
        torch.tensor(1.0),
        32,
        False,
    )


def features(m, E, p, v, prev, rec, a, pos, seed):
    den = m.denoiser
    p.shape[0]
    tc = m.cfg["edm"]["shortcut"]["context_signal"]
    code = torch.full_like(a, M.shortcut_code(tc, den.k_max.bit_length() - 1, den.k_max))
    pc, vc = M.context_noise((p, v), tc / den.k_max, torch.Generator().manual_seed(seed))
    angle = den.time_angles(torch.tensor(0.0), pos).unsqueeze(-3)
    base = GR.physical_base(den, pc, vc, rec, code, a)
    f = GR.current_tokens(den, base, m.belief.memory(prev), E.rotary, (angle.cos(), angle.sin()))
    return GR.take_windows(f, E.windows)


def probability(E, x):
    return GR.probabilities(E.head, x, E.mean, E.std, E.temperature, E.mixture)


class Data:
    def __init__(self):
        self.l = dict(np.load(S.LABELS / "s0_dev_labels.npz"))
        self.ep = S.episodes(self.l)
        self.lengths = self.l["ep_T"].astype(int)
        self.starts = np.r_[0, np.cumsum(self.lengths + 1)[:-1]]
        self.offset = self.starts - np.arange(len(self.ep))
        self.tape = np.load(W / "s1/results.samples.npz")["gaze_history"].astype(int)
        self.idx = {D.episode_fields(e)["episode_id"]: i for i, e in enumerate(self.ep)}
        assert len(self.idx) == len(self.ep)

    def gather(self, rows, width, seed=None):
        units = []
        for b, (i, t) in enumerate(rows):
            assert 0 <= t and t + width - 1 <= self.lengths[i]
            looks = (
                self.tape[self.starts[i] + t : self.starts[i] + t + width]
                if seed is None
                else D.fixation_prior(np.random.default_rng([seed, i, t]), (width,))
            )
            units.append([(i, b + 1, t + h, *f) for h, f in enumerate(looks)])
        c = T.tensors(D.gather(self.ep, units, sensor="artifacts/eda/s0"), CPU)
        c["first"][:, 0] = True
        return c


def combine(items):
    return {k: np.concatenate([r[k] for r in items]) for k in items[0]}


def measure(ids, x, mask=None, y=None):
    return Q.measure(x, np.ones_like(x, dtype=bool) if mask is None else mask, ids, y)


class Prior(nn.Module):
    """Exact zero-residual specialization of the archived prototype classifier."""

    def __init__(self):
        super().__init__()
        state = torch.load(
            T.ROOT / "artifacts/experiments/20261125_place_memory/run/place.pt",
            weights_only=False,
            map_location="cpu",
        )["motion"]
        assert not state["scale"].count_nonzero()
        self.net = nn.Sequential(
            nn.Linear(1321, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, 15)
        )
        self.register_buffer("protos", state["protos"])
        self.net.load_state_dict({k[4:]: v for k, v in state.items() if k.startswith("net.")})

    def forward(self, p, v, a):
        x = torch.cat((p.flatten(1).float(), v.float(), F.one_hot(a.clamp(min=0), 17).float()), -1)
        return self.net(x).view(len(a), -1, 3)[:, :, 0].log_softmax(-1)

    def sample(self, p, v, a, u):
        lp = self(p, v, a)
        i = (u[:, None] > lp.exp().double().cumsum(-1)).sum(-1).clamp_max(len(self.protos) - 1)
        return self.protos[i].long(), lp

    def index(self, delta):
        hits = (self.protos == delta[:, None]).all(-1)
        assert hits.any(1).all()
        return hits.long().argmax(1)


def prior():
    h = Prior()
    h.load_state_dict(torch.load(OUT / "adapt.pt", map_location="cpu", weights_only=True))
    return h.eval().requires_grad_(False)
