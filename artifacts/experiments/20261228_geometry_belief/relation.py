"""Change the question from one date to a displacement between dates.
Use the original learned update, budget, inputs and optimizer without changing any parent.
"""

import sys, math, json, time, copy
import torch
import numpy as np
from unittest.mock import patch
import confidence as L, trust as R, walk, walk_data as W, confidence_eval as CE
from confidence import E, B, MOMENT, FOLLOW, ROOT, BASE, D
from trajectory_data import R as R0
from pathlib import Path

HERE = BASE / "relations"
HERE.mkdir(exist_ok=True)
MODES = ["linked", "persistent", "persistent-linked"]


class Link(L.Interpret):
    def __init__(self, scheme, normalize, seed):
        super().__init__(scheme, normalize, seed)
        self.link = "linked" in scheme
        self.separate = "persistent" in scheme

    def codes(self, cue, ids):
        basis = self.basis()
        k = basis[ids]
        if self.link:
            assert ids.size(-1) in (2, R0)
            current = MOMENT if ids.size(-1) == 2 else FOLLOW
            return (k - basis[current][None, :, None, :]) / math.sqrt(2)
        return k

    def learn(self, native, rho, key, signal, accept, beta):
        if self.separate:
            native = torch.zeros_like(native)
            rho = torch.ones_like(rho)
        return super().learn(native, rho, key, signal, accept, beta)


def path(scheme, seed):
    return HERE / f"{scheme}-{seed}.pt"


def restore(mode, seed):
    if mode == "time":
        return L.restore(mode, seed)
    ck = torch.load(path(mode, seed), map_location="cpu", weights_only=True)
    assert ck["formula"] == B.sha(Path(L.__file__)) and ck["rel"] == B.sha(Path(__file__))
    obj = Link(mode, ck["state"]["statistics"], seed)
    obj.load_state_dict(ck["state"])
    return obj.eval().requires_grad_(False), ck


def train():
    train = L.bank(E.FIT)
    stop = L.bank(E.EARLY)
    for seed in E.SEEDS:
        for mode in MODES:
            dst = path(mode, seed)
            if dst.exists():
                continue
            with patch.object(L, "Interpret", Link):
                hit = L.fit(mode, seed, train, stop, L.N)
            hit.update(rel=B.sha(Path(__file__)))
            torch.save(hit, dst.with_suffix(".tmp"))
            dst.with_suffix(".tmp").replace(dst)


def temperature(mode, seed):
    fname = HERE / f"calibrated-{mode}-{seed}.json"
    if mode == "time":
        return R.selected()[str(seed)]
    return json.loads(fname.read_text())


def calibrate():
    source = L.bank(E.FIT)
    stop = L.bank(E.EARLY)
    for mode in MODES:
        for i, seed in enumerate(E.SEEDS):
            f = HERE / f"calibrated-{mode}-{seed}.json"
            if f.exists():
                continue
            net, ck = restore(mode, seed)
            if net.separate:
                source["native"].zero_()
                stop["native"].zero_()
            print("calibrate", mode, seed, flush=True)
            values = R.fit_one(R.build(net, source, i), R.build(net, stop, i))
            f.write_text(json.dumps(values, indent=1) + "\n")


def query(field, keys, s, t, linked):
    k = keys[s]
    if linked:
        k = (k - keys[t]) / math.sqrt(2)
    return (field @ k.unsqueeze(-1)).squeeze(-1)


def online(net, p, stat, period=8):
    book, ids, signal, a, beta = p
    native, fade = stat
    separate = getattr(net, "separate", False)
    link = getattr(net, "link", False)
    n = len(book)
    weight = net.head.softmax(0).view(1, 4, 1, 1)
    if separate:
        state = book.new_zeros(n, 2, D)
    else:
        state = native[:, 0].clone()
    latent = native.new_empty(n, 1001, 2, D)
    for t in range(1001):
        latent[:, t] = (state if separate else (state * weight).sum(1)) * 0.5
        if t >= 129 and (t - 129) % period == 0:
            z = (t - 129) // period
            k = book[0, ids[:, z]]
            if link:
                k = (k - book[0, t]) / math.sqrt(2)
            inc = signal[:, z] * a[:, z, :, None] / 0.5
            if separate:
                state = state + (inc - beta[:, z, :, None] * (k @ state.mT)).mT @ k
            else:
                prior = k[:, None] @ state.mT
                state = state + (inc[:, None] - beta[:, z, None, :, None] * prior).mT @ k[:, None]
        if (not separate) and t < 1000:
            state = native[:, t + 1] + (state - native[:, t]) * fade[:, t, :, None, None]
    return latent


def read(net, stamp, p, latent, lane, s, t, weighted=True):
    # lane, s, t are flat arrays of identical length. All rows use the same temporal basis.
    link = getattr(net, "link", False)
    h = latent[lane, t]
    d = query(h, p[0][0], s, t, link)
    if not weighted:
        return d
    observed = W.TIMES[::8]
    prior = R.trace(latent[:, observed], *p[2:])
    at = (t - 130) // 8
    feat = R.features(prior[lane, np.maximum(0, at)], d, h)
    gain = R.readout(feat, stamp)["selected"]
    gain[torch.as_tensor(at < 0)] = 0
    return d * gain[:, None]


if __name__ == "__main__":
    for what in sys.argv[1:]:
        if what == "train":
            train()
        elif what == "calibrate":
            calibrate()
        else:
            raise ValueError(what)
