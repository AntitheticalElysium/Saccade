"""Fit and qualify a display-only causal reader for ordinary pellets."""
import argparse
from collections import deque
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from saccade import data as D, train as T
from artifacts.pacman_display.readers import pellet_sites

from .pellet_read import encoded, observations
from .play import load_reader
from .temporal import REFIT, RUN, history_windows, mapped, HISTORY


class Net(nn.Sequential):
    def __init__(self, width):
        super().__init__(nn.Linear(width, 64), nn.GELU(), nn.Linear(64, 32), nn.GELU(), nn.Linear(32, 1))


@torch.inference_mode()
def features(reader, tokens):
    cells, _, dots = pellet_sites()
    z = mapped(reader, torch.as_tensor(tokens).float())[:, cells[:dots]]
    logits, old = observations(reader, tokens)
    return torch.cat((z, logits[:, :dots]), -1), old


def last_observed(y, steps):
    good = y >= 0
    ii = torch.arange(len(y))[:, None].expand_as(y)
    before = torch.where(good, ii, -1).cummax(0).values
    after = torch.where(good, ii, len(y)).flip(0).cummin(0).values.flip(0)
    last = torch.cat([torch.full_like(before[:1], -1), before[:-1]])
    next_ = torch.cat([after[1:], torch.full_like(after[:1], len(y))])
    known_last = (last >= 0) & (steps[last.clamp_min(0)] == steps[:, None])
    known_next = (next_ < len(y)) & (steps[next_.clamp_max(len(y)-1)] == steps[:, None])
    older = torch.gather(y, 0, last.clamp_min(0))
    later = torch.gather(y, 0, next_.clamp_max(len(y)-1))
    # A consumption is a clear disappearance of a previously seen ordinary dot.
    # Verify against the next visible sample where possible to reject sprite-edge ambiguity.
    removal = known_last & (older == 1) & (y == 0) & (~known_next | (later == 0))
    before_present = known_last & (older == 1)
    occluded_present = ~good & before_present & known_next & (later == 1)
    return removal, occluded_present, last


def rows(reader, encoder, eps, ids, rng, length=56):
    for i in ids:
        ep = eps[i]
        fields = D.episode_fields(ep)
        t = int(rng.integers(32, max(33, ep.T-length)))
        level = fields["level"][t:t+length]
        if bool((level != level[0]).any()):
            # History must not pool observations from two different boards.
            run = torch.nonzero(level != level[0])[0].item()
            level = level[:run]
        if len(level) < 8:
            continue
        arr, truth = encoded(encoder, eps, int(i), t, len(level))
        x, baseline = features(reader, arr)
        yield x.clone(), baseline[:, :x.shape[1]].clone(), truth[:, :x.shape[1]].clone(), level.clone(), ep.key


def stack(x, name):
    h = history_windows(x) if name != "frame" else x[:, None].expand(-1, HISTORY, -1, -1)
    return h.permute(0, 2, 1, 3).flatten(2)


def fit(tape, names):
    xs, ys, removals, near = [], [], [], []
    for x, _, y, lvl, _ in tape:
        gone, covered, _ = last_observed(y, lvl)
        xs.append(stack(x, "causal"))
        filled = torch.where(covered, torch.ones_like(y), y)
        ys.append(filled)
        removals.append(gone)
        near.append(covered)
    xs = torch.cat(xs).flatten(0, 1)
    y = torch.cat(ys).flatten()
    removals = torch.cat(removals).flatten().nonzero().flatten()
    near = torch.cat(near).flatten().nonzero().flatten()
    valid = (y >= 0).nonzero().flatten()
    mu, scale = xs[valid].mean(0), xs[valid].std(0).clamp_min(.003)
    xs.sub_(mu).div_(scale).clamp_(-10,10)
    out = {}
    print("train", len(tape), "ordinary sites", len(valid), "removal sites", len(removals),
          "occluded positives", len(near), flush=True)
    for name in names:
        torch.manual_seed(12158)
        g = torch.Generator().manual_seed(8381)
        net = Net(xs.shape[-1])
        opt = torch.optim.AdamW(net.parameters(), lr=.0015, weight_decay=.01)
        take = lambda ids, n: ids[torch.randint(len(ids), (n,), generator=g)]
        for _ in range(650):
            ids = take(valid, 512)
            if name != "smooth":
                # Give clear new removals their own training samples. Keep the negative sampling ratio matched
                # between current-only and causal arms.
                ids = torch.cat((ids[:448], take(removals, 48), take(near, 16)))
            z = xs[ids]
            if name == "frame":
                z = z.view(len(z), HISTORY, -1)[:, -1:].expand(-1, HISTORY, -1).flatten(1)
            loss = F.binary_cross_entropy_with_logits(net(z).flatten(), y[ids].float())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        out[name] = net.eval().requires_grad_(False)
    return out, mu, scale


def logits(net, mu, scale, x, name):
    z = ((stack(x, "causal") - mu) / scale).clamp(-10, 10)
    if name == "frame":
        z = z.view(*z.shape[:2], HISTORY, -1)[:, :, -1:].expand(-1, -1, HISTORY, -1).flatten(2)
    return net(z).squeeze(-1)


def metric(mask, y, level):
    gone, _, last = last_observed(y, level)
    valid_last = last.clamp_min(0)
    # Credit a deletion only if the reader also displayed it at its preceding visible-present frame.
    old_pred = mask.gather(0, valid_last)
    power = ((level[:-1] == level[1:])[:, None])
    return dict(sites=int((y >= 0).sum()), missed=int((~mask & (y == 1)).sum()),
                false=int((mask & (y == 0)).sum()),
                returns=int((mask[1:] & ~mask[:-1] & power).sum()),
                removals=int(gone.sum()), on_reveal=int((gone & ~mask & old_pred).sum()),
                absent_on_reveal=int((gone & ~mask).sum()))


def accumulate(total, update):
    for k, v in update.items():
        total[k] = total.get(k, 0) + v


@torch.inference_mode()
def evaluate(tape, models, mu, scale, limits):
    out = {k: {} for k in ("raw", *models)}
    for x, old, y, level, _ in tape:
        accumulate(out["raw"], metric(old, y, level))
        for k, net in models.items():
            p = logits(net,mu,scale,x,k) > limits[k]
            accumulate(out[k],metric(p,y,level))
    return out


@torch.inference_mode()
def calibrate(tape, models, mu, scale):
    cuts = np.arange(-1.25, 2.26, .25)
    base = {}
    scans = {k: [{} for _ in cuts] for k in models}
    for x,old,y,level,_ in tape:
        accumulate(base,metric(old,y,level))
        for k,net in models.items():
            p=logits(net,mu,scale,x,k)
            for threshold,total in zip(cuts,scans[k],strict=True):
                accumulate(total,metric(p>threshold,y,level))
    limits = {}
    for k,items in scans.items():
        best = min(range(len(cuts)), key=lambda i: (
            items[i]["on_reveal"] < base["on_reveal"],
            items[i]["false"] + items[i]["missed"] > base["false"] + base["missed"],
            items[i]["returns"], -items[i]["on_reveal"]))
        limits[k] = float(cuts[best])
    return limits, {"raw": base, **{k: scans[k][list(cuts).index(v)] for k,v in limits.items()}}


@torch.inference_mode()
def replay(reader, encoder, eps, source, mode):
    report = json.loads((source / (mode+".json")).read_text())
    for j,r in enumerate(report["rows"]):
        i,t,n = r["index"],r["prefix"],r["frames"]
        with np.load(source/f"{mode}-{j}.npz") as data:
            x, b = features(reader,torch.from_numpy(data["periphery"]))
        _,y=encoded(encoder,eps,i,t,n)
        yield x, b[:,:x.shape[1]], y[:,:x.shape[1]], D.episode_fields(eps[i])["level"][t:t+n], eps[i].key


class PelletDisplay:
    """One causal state per readout. Reset only on actual presentation board boundaries."""

    def __init__(self, reader, path):
        saved = torch.load(path, weights_only=True, map_location="cpu")
        if saved["reader_sha256"] != reader.bundle_sha256 or saved["world_sha256"] != reader.world_sha256:
            raise ValueError("Pellet display does not match the checkpoint and reader")
        self.reader, self.mode = reader, saved["mode"]
        self.mu, self.scale, self.threshold = saved["mean"], saved["scale"], saved["cut"]
        with torch.random.fork_rng(devices=[]):
            self.net = Net(len(self.mu))
        self.net.load_state_dict(saved["net"])
        self.net.eval().requires_grad_(False)
        self.history = deque(maxlen=HISTORY)

    def reset(self):
        self.history.clear()

    @torch.inference_mode()
    def step(self, tokens):
        x, raw = features(self.reader, tokens[None])
        self.history.append(x[0])
        h = tuple(self.history)
        h = (h[0],) * (HISTORY - len(h)) + h
        if self.mode == "frame":
            h = (h[-1],) * HISTORY
        z = torch.stack(h, 1).flatten(1)
        filt = self.net(((z - self.mu) / self.scale).clamp(-10, 10)).flatten() > self.threshold
        return torch.cat((filt, raw[0, len(filt):])).numpy()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint",type=Path)
    p.add_argument("label")
    p.add_argument("--source", type=Path, default=RUN, help="Directory holding the checkpoint-bound replay bundle")
    p.add_argument("--reader", type=Path, help="Detailed reader to fit against instead of the replay directory's reader")
    p.add_argument("--output", type=Path, help="Output directory for the fitted detector and qualification scores")
    p.add_argument("--modes", nargs="+", default=("uniform", "eye20"), help="Replay modes to score")
    a=p.parse_args()
    torch.set_num_threads(2)
    reader=load_reader(a.reader or (a.source/a.label/"reader.pt"))
    if reader.world_sha256 != T.file_sha256(a.checkpoint):
        raise ValueError("Reader does not match checkpoint")
    encoder,cfg=REFIT.frozen_encoder(a.checkpoint)
    eps=D.load_split(cfg)
    rng=np.random.default_rng(59002)
    dev_rng=np.random.default_rng(19235)
    train_ids=rng.permutation([i for i,e in enumerate(eps["train"]) if e.T>130])[:92]
    exclusion={r["episode"] for r in json.loads((a.source/a.label/"uniform.json").read_text())["rows"]}
    dev_ids=dev_rng.permutation([i for i,e in enumerate(eps["dev"]) if e.T>130 and e.key not in exclusion])[:28]
    train=list(rows(reader,encoder,eps["train"],train_ids[:68],rng))
    cal=list(rows(reader,encoder,eps["train"],train_ids[68:],rng))
    dev=list(rows(reader,encoder,eps["dev"],dev_ids,dev_rng))
    print("collected",len(train),len(cal),len(dev),flush=True)
    models, mu, scale=fit(train,("frame","smooth","causal"))
    caps,val=calibrate(cal,models,mu,scale)
    result={"calibration":val,"cuts":caps,"dev":evaluate(dev,models,mu,scale,caps)}
    for m in a.modes:
        result[m]=evaluate(replay(reader,encoder,eps["dev"],a.source/a.label,m),models,mu,scale,caps)
    out = a.output or RUN/a.label
    out.mkdir(exist_ok=True, parents=True)
    (out/"pellet-stability.json").write_text(json.dumps(result,indent=2)+"\n")
    for k,net in models.items():
        torch.save(dict(reader_sha256=reader.bundle_sha256,world_sha256=reader.world_sha256,
                        mode=k,mean=mu,scale=scale,cut=caps[k],net=net.state_dict()),out/f"pellet-{k}.pt")
    print(result,flush=True)


if __name__=="__main__":
    main()
