"""Readability after the learned bottleneck. Measurement only, no gradients reach any agent."""

from pathlib import Path
import numpy as np, torch, time, json
from torch import nn
import torch.nn.functional as F

R = Path(__file__).resolve().parent
D = Path.home() / ".cache/saccade_runs/20261220_law_demand/data"


def inputs():
    raw = torch.load(
        R.parent / "20261218_memory_in_belief/run/final_1800.pt",
        weights_only=False,
        map_location="cpu",
        mmap=True,
    )["belief"]
    weights = {"phase3": (raw["read.v.weight"], raw["read.v.bias"])}
    for arm in ("legacy", "legacy+bin", "legacy+only"):
        d = torch.load(R / "run" / f"{arm}_53782.pt", map_location="cpu", weights_only=True)
        weights[arm] = (d["block.v.weight"], d["block.v.bias"])
    rg = np.random.default_rng(1997)
    traces = {k: [] for k in weights}
    yy = []
    labels = []
    energies = {k: [] for k in weights}
    for g in range(28, 41):
        z = np.load(D / f"meta{g}.npz")
        t = np.where(z["valid"] & ~z["first"])[1].reshape(24, -1)
        chosen = np.arange(0, 5000, 5)[None, :] + rg.integers(0, 5, (24, 1000))
        timeindex = np.take_along_axis(t, chosen, axis=1)
        lane = np.arange(24)[:, None]
        r = torch.tensor(z["reward"][lane, timeindex]).float().flatten()
        done = torch.tensor(z["done"][lane, timeindex]).float().flatten()
        cmd = torch.tensor(z["act"][lane, timeindex - 1]).long().flatten()
        pair = torch.stack([r.sign() * torch.log1p(r.abs()), done], 1)
        y = (
            (((pair[:, 0] + np.log1p(0.9)) / (np.log1p(0.9) + np.log1p(1.1))) * 256)
            .floor()
            .long()
            .clamp(0, 255)
        )
        yy.append(y)
        labels.append(r)
        oh = F.one_hot(y, 256).float()
        vals = []
        for name in ["p", "g", "fix", "v"]:
            data = np.load(D / f"{g}_{name}.npy", mmap_mode="r")
            a = data[np.arange(24)[:, None, None], np.stack([timeindex - 1, timeindex], 2)]
            a = torch.tensor(a).reshape(24000, 2, -1).float()
            if name == "fix":
                a = F.one_hot(7 * (a[:, :, 0] - 1).long() + (a[:, :, 1] - 1).long(), 49).float()
            vals.append(a)
        x = torch.cat([torch.cat(vals, 2).flatten(1), F.one_hot(cmd, 17).float()], 1).bfloat16().float()
        for arm, (w, b) in weights.items():
            w = w.bfloat16().float()
            direct = (
                oh if arm == "legacy+only" else (torch.cat([pair, oh], 1) if arm == "legacy+bin" else pair)
            )
            tail = direct.bfloat16().float() @ w[:, -direct.shape[1] :].T
            base = 0.0 if arm == "legacy+only" else x @ w[:, : x.size(1)].T
            actual = (base + b + tail).bfloat16().float()
            if g >= 37:
                energies[arm].append(torch.stack([tail.square().sum(1), actual.square().sum(1), r != 0], 1))
            traces[arm].append(actual.half())
    return torch.cat(yy), torch.cat(labels), traces, energies


def main():
    torch.set_num_threads(2)
    y, r, inputs_, energy = inputs()
    n = 216000
    labels = y[:n].unique()
    assert torch.isin(y[n:], labels).all()
    y = torch.searchsorted(labels, y)
    out = {}
    for arm, parts in inputs_.items():
        raw = torch.cat(energy[arm])
        signal = raw[raw[:, 2] > 0]
        ratio = (signal[:, 0].mean() / signal[:, 1].mean()).sqrt()
        x = torch.cat(parts).float()
        x = (x - x[:n].mean(0)) / x[:n].std(0).clamp_min(1e-4)
        trials = []
        for seed in (238, 239):
            torch.manual_seed(seed)
            layer = nn.Sequential(nn.Linear(x.shape[-1], 128), nn.SiLU(), nn.Linear(128, len(labels)))
            opt = torch.optim.AdamW(layer.parameters(), lr=0.003)
            for epoch in range(10):
                for j in torch.randperm(n).split(1024):
                    opt.zero_grad(set_to_none=True)
                    F.cross_entropy(layer(x[j]), y[j]).backward()
                    opt.step()
            with torch.no_grad():
                v = layer(x[n:])
                truth = y[n:]
                loss = F.cross_entropy(v, truth, reduction="none")
                acc = (v.argmax(1) == truth).float()
                row = {}
                for key, sel in [
                    ("all", r[n:] == r[n:]),
                    ("positive", r[n:] > 0),
                    ("negative", r[n:] < 0),
                    ("zero", r[n:] == 0),
                ]:
                    row[key] = dict(
                        hit=float(acc[sel].mean()), loss=float(loss[sel].mean()), n=int(sel.sum())
                    )
                trials.append(row)
        out[arm] = dict(direct_norm_fraction=float(ratio), fits=trials)
        print(
            arm,
            round(float(ratio), 5),
            *[round(np.mean([z[k]["hit"] for z in trials]), 4) for k in ("negative", "positive")],
            flush=True,
        )
    (R / "projection.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
