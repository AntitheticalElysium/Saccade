"""Calibrate the historical prototype motion predictor on each current frozen visual encoder."""

import json
import sys
from importlib import import_module

import numpy as np
import torch

from saccade import data as D
from saccade import model as M
from saccade import train as T

from .common import ORIG, OUT


def get_head():
    legacy = import_module("artifacts.experiments.20261125_place_memory.place")
    state = legacy.load()["motion"].cpu().state_dict()
    net = legacy.Motion(state["protos"], state["scale"])
    net.load_state_dict(state)
    return net


def draw(net, p, v, action, uniform, return_logp=False):
    # The fitted within-prototype variance of this sensor is exactly zero. Sample its
    # categorical variable without adding the numerical likelihood floor to the address.
    if not getattr(net, "_verified_support", False):
        assert bool((net.scale == 0).all()) and torch.equal(net.protos, net.protos.long().float())
        net._verified_support = True
    with torch.autocast(p.device.type, enabled=False):
        lp, centres, _ = net(p.float(), v.float(), action)
        ix = (uniform[:, None] > lp.exp().double().cumsum(-1)).sum(-1).clamp_max(len(net.protos) - 1)
        step = centres[torch.arange(len(ix), device=p.device), ix]
    return (step.long(), lp) if return_logp else step.long()


@torch.no_grad()
def collect(enc, cfg, episodes, limit, rng):
    data = [[], [], [], []]
    sizes = []
    for ep in episodes:
        length = min(ep.T, limit)
        start = int(rng.integers(ep.T - length + 1))
        xx = []
        vv = []
        for left in range(start, start + length, 100):
            frame = torch.from_numpy(D.frames_of(ep, left, min(start + length, left + 100) - 1))
            p, v = enc.periphery(frame)
            xx.append(p.half())
            vv.append(v.half())
        seq = D.position(cfg["memory"]["sensor"], ep, np.arange(start, start + length + 1))
        acts = D.RP.episode_fields(ep.shard, ep.slot)["actions_taken"][start : start + length].long()
        for out, x in zip(
            data, (torch.cat(xx), torch.cat(vv), acts, torch.from_numpy(np.diff(seq, axis=0)).long())
        ):
            out.append(x)
        sizes.append(length)
    return [torch.cat(x) for x in data], sizes


def main(writer, seed):
    torch.set_num_threads(2)
    out = OUT / f"prior_{writer}_{seed}.pt"
    if out.exists():
        return
    cfg = T.load_cfg()
    sd = torch.load(
        ORIG / f"train_{writer}_{seed}_96_16/world.pt", map_location="cpu", mmap=True, weights_only=True
    )
    enc = M.Perception(cfg)
    enc.load_state_dict({k[11:]: v for k, v in sd.items() if k.startswith("perception.")})
    split = D.load_split(cfg)
    rng = np.random.default_rng(72281)
    ep = [split["train"][i] for i in rng.choice(len(split["train"]), 288, replace=False)]
    dev = [split["dev"][i] for i in rng.choice(len(split["dev"]), 64, replace=False)]
    train, _ = collect(enc, cfg, ep[:256], 512, rng)
    validation, _ = collect(enc, cfg, ep[256:], 384, rng)
    test, span = collect(enc, cfg, dev, 384, rng)
    torch.manual_seed(521)
    net = get_head()
    assert set(map(tuple, torch.unique(train[3], dim=0).tolist())) == set(map(tuple, net.protos.tolist()))

    def targets(d):
        return (d[:, None] == net.protos).all(-1).int().argmax(-1)

    def scores(set_):
        pp, v, a, d = set_
        logp = []
        with torch.no_grad():
            for sl in torch.arange(len(a)).split(512):
                logp.append(net(pp[sl].float(), v[sl].float(), a[sl])[0])
        return torch.cat(logp)

    def nll(set_):
        return -scores(set_)[torch.arange(len(set_[2])), targets(set_[3])].mean().item()

    before = nll(validation)
    opt = torch.optim.AdamW(net.net.parameters(), lr=0.0005)
    best = float("inf")
    vals = []
    for epoch in range(8):
        for ix in torch.randperm(len(train[2])).split(256):
            p, v, a, d = (t[ix] for t in train)
            lp = net(p.float(), v.float(), a)[0]
            loss = torch.nn.functional.nll_loss(lp, targets(d))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        val = nll(validation)
        vals.append(val)
        if val < best:
            best = val
            torch.save(net.state_dict(), out.with_suffix(".tmp"))
    net.load_state_dict(torch.load(out.with_suffix(".tmp"), weights_only=True))
    lp = scores(test)
    target = targets(test[3])
    moved = test[3].any(1)
    # Define movement commands from TRAIN's observed variation, for reporting only.
    variable = torch.tensor(
        [len(torch.unique(train[3][train[2] == i], dim=0)) > 1 for i in range(cfg["data"]["actions"])]
    )
    command = variable[test[2]]
    ptrue = lp.exp()[torch.arange(len(lp)), target]
    rows = []
    for z in torch.multinomial(lp.exp(), 4, replacement=True).T:
        dif = net.protos[z].long() - test[3]
        left = hit = count = 0
        for n in span:
            err = torch.cat([torch.zeros(1, 2, dtype=torch.long), dif[left : left + n].cumsum(0)])
            hit += int((err[16:] == err[:-16]).all(1).sum())
            count += max(n - 15, 0)
            left += n
        rows.append([hit, count])
    report = dict(
        train=len(train[2]),
        validation=len(validation[2]),
        test=len(test[2]),
        initial_val_nll=before,
        validation_nll=vals,
        test_nll=nll(test),
        movement_probability=ptrue[command].mean().item(),
        blocked_probability=ptrue[command & ~moved].mean().item(),
        moved_probability=ptrue[moved].mean().item(),
        blocked=int((command & ~moved).sum()),
        moved=int(moved.sum()),
        pose16=sum(r[0] for r in rows) / sum(r[1] for r in rows),
        prototypes=net.protos.tolist(),
        scale=net.scale.tolist(),
    )
    out.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    out.with_suffix(".tmp").replace(out)
    print(writer, seed, report, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
