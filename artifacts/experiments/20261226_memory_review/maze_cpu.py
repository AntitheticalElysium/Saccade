"""CPU-only reference for the pilot. Read-only on reviewer and training code.
The attention reduction is the published literal formula, grouped by candidate ranges.
"""

import sys
import os
import math
import time
import resource
from pathlib import Path
from types import SimpleNamespace
import numpy as np

D = Path(__file__).resolve().parent
ROOT = D.parents[2]
R = D / "run"
E = D.parent
A = E / "20261225_grown_together"
B = Path.home() / ".cache/saccade_runs"
assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
sys.path[:0] = [str(A / "arm/maze"), str(A), str(E / "20261223_writer_review")]
import torch
import torch.nn.functional as F
from saccade import model as M, motor as MO, asking as AS, data as DATA, train as TR, watch as WA
import exam as EX, judge as J
from cpu import cpu
from contextlib import contextmanager

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
M.FunctionalMamba3.forward = cpu
EX.DEV = J.DEV = torch.device("cpu")
T0 = time.monotonic()


def note(*args):
    print(
        round(time.monotonic() - T0, 2),
        round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024),
        *args,
        flush=True,
    )


def reduce(y, count, fresh, none, lie, key, kin, val, src, where, spans, pair, quality, nt, length, *new):
    assert not new and key.device.type == "cpu"
    Q, H, P = count.shape
    S = Q // len(where)
    n = pair.shape[-1]
    W = lie.shape[-1]
    out = val.new_zeros(Q, H, val.shape[-1], dtype=torch.float32)
    ret = out.new_zeros(Q, H, W)
    if not src.numel():
        return out, ret
    asking = torch.arange(Q).repeat_interleave(spans[:, 1])
    values = src.long()
    stamp = values // S
    t = where[asking // S]
    diff = (t - stamp).float().clamp(min=1).log()
    lo = torch.full((Q,), torch.inf).scatter_reduce(0, asking, diff, "amin")
    begin = key.shape[-1]
    size = kin.shape[-1] // (P - nt)
    assert begin + kin.shape[1] == y.shape[-1]
    peak = none.clone().float()
    w = torch.empty(len(src), H)
    for a in range(0, len(src), 24576):
        s = slice(a, a + 24576)
        i = asking[s]
        kt = (y[i, :begin] * key[values[s]].float()).view(len(i), nt, -1).sum(-1)
        km = (y[i, begin:] * kin[stamp[s]].float()).view(len(i), P - nt, size).sum(-1)
        matches = torch.cat((kt, km), 1)
        way = pair[values[s] % S, i % S] if pair.ndim == 3 else pair[s]
        loc = (way[:, None] * lie[i, :, :n]).sum(-1)
        z = (
            (matches[:, None] * count[i]).sum(-1)
            + loc
            - (diff[s] - lo[i])[:, None] * fresh[i]
            + quality[stamp[s], None]
        )
        peak.scatter_reduce_(0, i[:, None].expand_as(z), z, "amax")
        w[s] = z
    w = (w - peak[asking]).exp()
    norm = (none.float() - peak).exp().index_add_(0, asking, w)
    w /= norm[asking]
    for a in range(0, len(src), 24576):
        s = slice(a, a + 24576)
        i = asking[s]
        v = val[values[s]].float()
        way = pair[values[s] % S, i % S] if pair.ndim == 3 else pair[s]
        k = F.pad(torch.cat([way, torch.ones(len(i), 1), diff[s, None]], 1), (0, W - n - 2))
        out.index_add_(0, i, w[s, :, None] * v[:, None])
        ret.index_add_(0, i, w[s, :, None] * k[:, None])
    return out, ret


AS.Recall.apply = staticmethod(reduce)
_orig = M.place_context


def context(den, x, act, mem, *rest, **kw):
    return _orig(den, x, act, tuple(a.float() for a in mem), *rest, **kw)


M.place_context = context


def check():
    import test_asking as test

    test.DEV = "cpu"
    for table in [False, True]:
        sizes, h, st, idx, p = test.made(table)
        y = reduce(
            *h.values(),
            st["key"].flatten(0, 2),
            st["kin"].flatten(0, 1),
            st["val"].flatten(0, 2),
            *idx.values(),
            st["quality"].flatten(),
            4,
            p["T"],
        )
        literal = test.plain(
            *h.values(),
            st["key"].flatten(0, 2),
            st["kin"].flatten(0, 1),
            st["val"].flatten(0, 2),
            *idx.values(),
            st["quality"].flatten(),
            sizes,
            p["NS"],
        )
        for a, b in zip(y, literal):
            torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)
        note("explicit multi-field scores", table, max(float((a - b).abs().max()) for a, b in zip(y, literal)))


def net(ep):
    torch.manual_seed(991)
    path = ROOT / f"artifacts/saccade_asking_maze/p1_world1/ckpt_{ep:02d}.pt"
    ck = torch.load(path, weights_only=False, map_location="cpu", mmap=True)
    cfg = ck["cfg"]
    model = M.M0(cfg).eval().requires_grad_(False)
    model.load_state_dict(ck["model"])
    fields = model.denoiser.place.fields
    motor = MO.Motor(cfg, sum(fields.moments.values())).requires_grad_(False).eval()
    motor.load_state_dict(ck["motor"]["motor"])
    for ask in motor.asks.values():
        ask.back.register_forward_pre_hook(lambda _m, inputs: (inputs[0].float(),))
    motor.entries = 8192
    note("loaded", ep, fields.on.tolist(), M.__file__)
    return model, cfg, SimpleNamespace(motor=motor, fields=fields)


def prep(i, model, cfg):
    z = np.load(D / "maze_metadata.npz")
    g, j = int(z["g"][i]), int(z["j"][i])
    ep = DATA.Episode("artifacts/maze_v2", g, j, 1000, f"maze-v2:{g}:{j}")
    f = DATA.episode_fields(ep)
    assert f["episode_id"] == ep.key and f["split"] == "probe" and f["size"] == 15
    seen, st = EX.lived(model, cfg, [ep], i)
    assert np.array_equal(z["goal"][i], seen["goal"][:-1])
    assert np.array_equal(seen["c"]["action"][0, :-1].numpy(), z["action"][i])
    DATA.shard.cache_clear()
    st.rekey(model.denoiser.place.fields, st.t)
    note("history", i, g, j, st.t)
    return seen, st, ep


def prior(i):
    return np.sort(np.random.default_rng([3, i]).choice(np.arange(3, 1001 // 64), 8, replace=False)) * 64


def smoke():
    check()
    model, cfg, w = net(1)
    i = 0
    stx, st, ep = prep(i, model, cfg)
    a = int(prior(i)[-1])
    win = EX.Window(model, cfg, stx, st, 0, a)
    note("window", a)
    # The native bfloat16 attention receives the scale-normalized questions.
    # CPU casts the result of the bfloat16 read to the projection weight dtype.
    trial = []
    for tag in ("own", "cut"):
        v = EX.answer(
            w, win, reach=(lambda s, l, r, c, ok: r >= s.row.flatten()[:, None] - 64) if tag == "cut" else None
        )
        assert torch.isfinite(v).all()
        note("logits", tag, v.shape, v[0].tolist())
        trial.append(v)
    note("mean logit distance", float((trial[0] - trial[1]).abs().mean()))
    assert not torch.cuda.is_initialized()


if __name__ == "__main__":
    with torch.no_grad():
        smoke()
