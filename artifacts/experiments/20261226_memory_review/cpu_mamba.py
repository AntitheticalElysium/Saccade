"""CPU test of the same stored checkpoints. One process imports one implementation. No source files are changed."""

from pathlib import Path
import os
import sys
import math
import time
import json
import resource
import numpy as np

D = Path(__file__).resolve().parent
X = D.parent
ROOT = X.parents[1]
ARM = X / "20261225_grown_together"
R = D / "run"
CACHE = Path.home() / ".cache/saccade_runs/20261225_grown_together"
assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
NAME = sys.argv[1]
NEW = NAME == "new"
assert NAME in ("new", "old")
E = int(sys.argv[2])
sys.path[:0] = [str(ARM / "arm" / "craftax" if NEW else ROOT), str(ARM), str(X / "20261223_writer_review")]
import torch
import torch.nn.functional as F
from saccade import model as M, data as DATA, train as TRAIN
from cpu import cpu

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
M.FunctionalMamba3.forward = cpu
import judge

judge.DEV = torch.device("cpu")
snap = (
    ROOT / "artifacts" / ("saccade_asking_craftax" if NEW else "saccade_ap15") / "p1_world1" / f"ckpt_{E:02d}.pt"
)
START = time.monotonic()
STORE = "artifacts/craftax_persistent_v1"


def note(*a):
    print(
        round(time.monotonic() - START, 1),
        round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024),
        *a,
        flush=True,
    )


def load():
    ck = torch.load(snap, map_location="cpu", mmap=True, weights_only=False)
    cfg = ck["cfg"]
    model = M.M0(cfg).eval().requires_grad_(False)
    model.load_state_dict(ck["model"])
    assert NEW == hasattr(model.belief, "recollection") and (not torch.cuda.is_initialized())
    note(NAME, E, TRAIN.__file__, len(ck["model"]))
    return model, cfg


def episodes(n):
    g = 89 + n // 24
    with np.load(ROOT / STORE / f"labels/batch-{g:06d}.npz") as lab:
        slots = lab["ep_slot"][lab["ep_world"] == 2136 + n]
        a = [
            DATA.Episode(STORE, g, int(j), int(lab["ep_T"][j]), "", str(2136 + n), int(lab["ep_life"][j]))
            for j in slots
        ]
    assert sum(t.T for t in a) == 2520
    return a


def encode(model, cfg, i, rngseed=0):
    eps = episodes(i)
    rng = np.random.default_rng([rngseed, eps[0].shard, eps[0].slot])
    recs = [(j, 1, t, *DATA.fixation_prior(rng, ())) for j, e in enumerate(eps) for t in range(e.T + 1)]
    c = TRAIN.tensors(DATA.gather(eps, [recs], cfg["memory"].get("sensor")), torch.device("cpu"))
    DATA.shard.cache_clear()
    parts = []
    embs = []
    state = model.record.zero(1, "cpu")
    for j in range(0, len(recs), 128):
        sl = slice(j, j + 128)
        p = model.perception(c["frames"][:, sl], c["fixation"][:, sl])
        _, after = model.record.scan(p.p, c["first"][:, sl], state)
        state = after[:, -1].clone()
        parts.append(p.parts())
        embs.append(model.belief.percept_embed(p, after))
    pe = M.Percept(*(torch.cat(a, 1) for a in zip(*parts)), c["fixation"])
    e = torch.cat(embs, 1)
    c.pop("frames")
    return dict(c=c, pe=pe, e=e, episode=i)


def yhat(model, ev, st=None):
    c = ev["c"]
    e = ev["e"]
    x = model.belief.tokens(e, c["reward"], c["terminated"], c["action"])
    y, _ = model.belief(
        x,
        model.belief.initial(1, "cpu"),
        c["first"].long().cumsum(1).repeat_interleave(2, 1),
        fresh=torch.arange(x.shape[1] // 2)[None] == 0,
    )
    return torch.cat([torch.zeros_like(y[:, :1]), y[:, 1::2][:, :-1]], 1) * (~c["first"])[..., None]


def metric(model, ev, before):
    r = ev["c"]["reward"][0]
    term = ev["c"]["terminated"][0]
    h = model.outcome.features(before[0], None)
    return (
        torch.stack(
            [
                model.outcome.reward_logp(h, r),
                F.logsigmoid(torch.where(term, 1.0, -1.0) * (-model.outcome.cont_logit(h, r))),
            ],
            1,
        )
        .float()[~ev["c"]["first"][0]]
        .numpy()
    )


def fetch_native(k=E):
    file = CACHE / f"craftax-{k:02d}-rewards{'-today' if not NEW else ''}.npz"
    if file.exists():
        data = np.load(file)["rows"]
        return {i: data[data[:, 0] == i] for i in np.unique(data[:, 0]).astype(int)}
    return None


@torch.no_grad()
def test(i=0):
    model, cfg = load()
    orig = fetch_native()
    for idx in [i, i + 72]:
        ev = encode(model, cfg, idx)
        note("encoded", idx, ev["e"].shape)
        if NEW:
            before, after, st = TRAIN.live(model, cfg, ev["c"], ev["pe"], ev["e"], None, gen=None)
        else:
            before = yhat(model, ev)
        own = metric(model, ev, before)
        note("forecast", idx, -own.mean(0))
        assert np.isfinite(own).all() and len(own) == 2520
        if orig:
            assert np.allclose(ev["c"]["reward"][0][~ev["c"]["first"][0]].numpy(), orig[idx][:, 2])
            k = orig[idx][:, 4:6]
            note("native", -k.mean(0), "diff", np.abs(own - k).mean(0), "r", np.corrcoef(own[:, 0], k[:, 0])[0, 1])
        if NEW:
            empty = model.denoiser.place.store(1, 16, "cpu")
            empty.t = 16
            a, b, _ = TRAIN.live(model, cfg, ev["c"], ev["pe"], ev["e"], None, gen=None, other=empty)
            cut = metric(model, ev, a)
            note("empty Y", (own - cut).mean(0), "gpu", (k - orig[idx][:, 8:10]).mean(0))
            os0 = TRAIN.live(model, cfg, ev["c"], ev["pe"], ev["e"], None, gen=None, other=st)[0]
            note("own return", np.max(abs(own - metric(model, ev, os0))))
    assert not torch.cuda.is_initialized()


if __name__ == "__main__":
    test(*map(int, sys.argv[3:]))
