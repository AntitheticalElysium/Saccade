"""Frozen world reads with uncertainty over whether a projected cell is usable.
All movement measurements, even badly shifted ones, stay in the original episode in full.
"""

import ctypes as ct, sys, time, json, gc
from unittest.mock import patch
import torch, numpy as np
import segments as S
from variants import replacement
import world as W
from world import M, SP, HERE, HOME
import world_extra as WX, forecast
import interval_fit as I, interval_density as U, interval_data as D

dll = ct.CDLL(str(W.OUT / "admission.so")).segmented
dll.argtypes = [ct.c_int] * 14 + [ct.c_void_p] * 16
dll.restype = ct.c_int

forward = replacement(
    S.forward,
    [
        (
            "    assert not new and",
            """    pair, probability = pair
    assert probability.numel()==len(src) and probability.dtype==torch.float32
    assert not new and""",
        ),
        (
            "    xs.extend([torch.zeros(q, h, val.shape[1])",
            "    xs.append(probability.contiguous())\n    xs.extend([torch.zeros(q, h, val.shape[1])",
        ),
    ],
    lib=dll,
)
ARMS = ("poor-guarded", "poor-bare", "clean-guarded")


def model():
    with patch.object(I, "dest", lambda m, t, k: U.file(True, m, t, k)):
        return I.saved("joint", "interval", W.TAPE)[0]


def prefix(net, g, j, dataset, known=True):
    # This reuses exactly the body and sensor inputs scored before. No reliability label.
    data, c, *_ = dataset
    pose = data["pose"][0]
    raw = {k: v[j] for k, v in W.W.E.sensor(g).items()}
    if known:
        r = W.N.D.shard("artifacts/maze_v2", g)[j]
        action = r["actions_taken"]
        assert torch.equal(action[: c["action"].shape[1] - 1].long(), c["action"][0, :-1].long())
    else:
        action = c["action"][0, :-1].long()
    signal = D.local_sensor(pose, raw, action, "correct")
    return net.evidence(signal[None])[0]


def radius(views, cells):
    # Each pair of sides has equations a.P + b >= 0 and c.P + d <= 0.
    # The value at the center is w/2. Convert this into a planar motion allowance.
    indices = torch.stack([cells % 9, cells // 9], -1)
    edge = indices[None, :, :, None, None] + views.new_tensor([0.0, 1.0])[None, None, None, :, None]
    normal = views[:, None, :2, None, :2] - edge * views[:, None, 2:3, None, :2]
    return 0.5 / normal.norm(dim=-1).amax((2, 3)).clamp_min(1.0e-5)


def confidence(prefix, st, pose, index, blank, stats, constant=None):
    src, row, spans, pair = index
    slots = len(st.slots)
    assert st.world.shape[0] == 1
    if constant is not None:
        return torch.full(src.shape, float(constant), dtype=torch.float32)
    if not len(src):
        return src.float()
    cell = torch.repeat_interleave(spans[:, 1].long(), output_size=len(src))
    t = row[cell // slots].long() - blank
    s = src.long() // slots - blank
    assert (s >= 0).all() and (t > s).all() and t.max() < len(prefix)
    var = 0.001 * (prefix[t - 1] - prefix[s]).float() + 0.0001
    # The first geometry term is standardized log optical depth.
    mean, std = st.scale
    w = torch.exp(pair[:, 0] * std[0] + mean[0])
    factor = radius(SP.view(pose), st.slots).flatten()[cell]
    r = w * factor
    mass = 1.0 - torch.square((1.0 + r.square() / (4.0 * var)).reciprocal())
    assert torch.isfinite(mass).all() and mass.min() >= 0.0 and mass.max() <= 1.0
    early = (t - s) < 65
    for name, m in (("near", early), ("older", ~early)):
        stats[name][0] += int(m.sum())
        stats[name][1] += float(mass[m].double().sum())
    return mass


def add_weight(state, trace, const):
    base = state.corrected
    state.census = dict(near=[0, 0.0], older=[0, 0.0])

    def custom(store, lane, row, pos, world, life, stop):
        ix = base(store, lane, row, pos, world, life, stop)
        p = confidence(trace, store, pos, ix, state.blank, state.census, const)
        return (*ix[:3], (ix[-1], p))

    state.corrected = custom
    return state


def call(net, cfg, reader, data, mode, questions, trace, const=None, smoke=False):
    original = W.Shift

    def make():
        cls = original if mode == "bare" else WX.Checked
        return cls(mode, data[0], data[-1].size(1))

    state = add_weight(make(), trace, const)
    with (
        S.active(),
        patch.object(M.AS.Recall, "apply", staticmethod(forward)),
        patch.object(W, "Shift", lambda *args: state),
    ):
        out = W.evaluate(net, cfg, reader, data, mode, questions, smoke)
    out.update(weights=np.array(list(state.census.values())))
    return out


@torch.no_grad()
def verify():
    net, cfg, _ = W.network(2)
    rgb = W.rgb()
    g, j, n = 10, 0, 202
    data = W.collect(net, g, j, "poor", n)
    fit = model()
    seq = prefix(fit, g, j, data)
    existing = fit.evidence(D.ready(g, "poor")[[j], 0])[0]
    assert torch.equal(seq, existing)
    times = [67, 154, 183]
    with S.active(), patch.object(W, "Shift", WX.Checked):
        plain = W.evaluate(net, cfg, rgb, data, "guarded", times, True)
    one = call(net, cfg, rgb, data, "guarded", times, seq, 1.0, True)
    zero = call(net, cfg, rgb, data, "bare", times, seq, 0.0, True)
    # Keep normal behavior and prior. Register empty spatial candidates on all writes and reads.
    disabled = W.Shift("bare", data[0], n)
    disabled.corrected = empty_call(disabled.corrected)
    with S.active(), patch.object(W, "Shift", lambda *args: disabled):
        off = W.evaluate(net, cfg, rgb, data, "bare", times, True)
    report = {}
    for label, a, b in [("one", one, plain), ("zero", zero, off)]:
        scores = {
            k: float(np.max(abs(a[k].astype(float) - b[k].astype(float))))
            for k in ("scores", "belief", "views", "notes", "prior")
        }
        print("equivalence", label, scores, flush=True)
        assert max(scores.values()) < 0.0001
        report[label] = scores
    soft = call(net, cfg, rgb, data, "guarded", times, seq, None, True)
    q = D.ready(g, "poor")[[j], 0].clone()
    q[:, 154:] = 0.0
    other = fit.evidence(q)[0]
    assert torch.equal(seq[:154], other[:154]) and not torch.equal(seq[155:], other[155:])
    changed = call(net, cfg, rgb, data, "guarded", times, other, None, True)
    assert np.array_equal(soft["scores"][:2], changed["scores"][:2])
    n = float(np.max(abs(soft["scores"][2] - changed["scores"][2])))
    assert n > 0.0
    report.update(after=n, census=soft["weights"].tolist(), prefix=True)
    (HOME / "admission_check.json").write_text(json.dumps(report, indent=1) + "\n")


def empty_call(fn):
    def f(st, lane, row, pos, world, life, stop):
        return fn(st, lane, row, pos, torch.full_like(world, -1), life, stop)

    return f


def file(g, j, k):
    return HERE / f"accept-{g}-{j}-{k}.npz"


def provenance(meta):
    source = forecast.history()
    source.update(
        {
            n: W.N.sha(HOME / n)
            for n in (
                "admission.py",
                "admission_build.py",
                "world_extra.py",
                "trust.py",
                "trust_fit.json",
                "interval_data.py",
                "interval_fit.py",
                "interval_density.py",
            )
        }
    )
    source.update(
        model=meta["model"],
        reader=W.N.sha(HERE / "reader.pt"),
        kernel=W.N.sha(W.OUT / "admission.so"),
        time=W.N.sha(W.L.path("time", W.TAPE)),
        basis=W.N.sha(W.C.path("conditional", "delta", W.TAPE)),
        precision=W.N.sha(U.file(True, "joint", "interval", W.TAPE)),
    )
    return json.dumps(source, sort_keys=True)


@torch.no_grad()
def run(order, arms):
    assert not torch.cuda.is_available()
    net, cfg, meta = W.network(2)
    reader = W.rgb()
    fit = model()
    signature = provenance(meta)
    tic = time.monotonic()
    for g, j in order:
        t, kind = W.panel_pairs(g, j)
        old = None
        for k in arms:
            tag = ARMS[k]
            dest = file(g, j, tag)
            if dest.exists():
                with np.load(dest) as z:
                    assert str(z["source"]) == signature and np.array_equal(t, z["t"])
                continue
            sensor, where = tag.split("-")
            if old != sensor:
                data = W.collect(net, g, j, sensor, 1001)
                uncertainty = prefix(fit, g, j, data)
                past = D.ready(g, sensor)
                assert torch.equal(fit.evidence(past[[j], 0])[0], uncertainty)
                old = sensor
            outcome = call(net, cfg, reader, data, where, t, uncertainty)
            answer = outcome["weights"]
            assert np.all(answer[:, 0] > 0)
            out = np.round(answer[:, 1] / answer[:, 0], 4)
            with dest.with_suffix(".tmp").open("wb") as f:
                np.savez(
                    f,
                    **outcome,
                    g=g,
                    j=j,
                    t=t,
                    kind=kind,
                    reward=data[1]["reward"][0, 1:].numpy(),
                    arm=tag,
                    source=signature,
                )
            dest.with_suffix(".tmp").replace(dest)
            print("saved", g, j, tag, out, round(time.monotonic() - tic, 2), flush=True)
            gc.collect()
        W.D.shard.cache_clear()


if __name__ == "__main__":
    if sys.argv[1] == "verify":
        verify()
    else:
        which = {"first": forecast.ORDER[:24], "other": forecast.ORDER[24:]}[sys.argv[1]]
        run(which, list(map(int, sys.argv[2:])) or list(range(len(ARMS))))
