"""Diagnostic only. Is outcome information present in a *single* state before combining earlier rows?"""

from pathlib import Path
import json, torch, numpy as np, time
from torch import nn
from torch.nn import functional as F

p = Path(__file__).resolve().parent
root = Path.home() / ".cache/saccade_runs/20261220_law_demand/data"


def run():
    torch.set_num_threads(2)
    a = []
    clock = time.monotonic()
    # Sample by time with a different random offset at each interval, never by outcome.
    rg = np.random.default_rng(1997)
    for g in range(28, 41):
        z = np.load(root / f"meta{g}.npz")
        h = np.load(p / "run" / f"features{g}.npy", mmap_mode="r")
        t = np.where(z["valid"] & ~z["first"])[1].reshape(24, 5000)
        ids = np.arange(0, 5000, 5)[None, :] + rg.integers(0, 5, (24, 1000))
        step = np.take_along_axis(t, ids, axis=1)
        idx = np.arange(24)[:, None]
        r = z["reward"][idx, step]
        done = z["done"][idx, step]
        a.append((r, done, h[idx, step - 1, 1], h[idx, step, 3], h[idx, step, 0]))
    reward, done, before, sensory, post = [torch.from_numpy(np.concatenate(v)) for v in zip(*a)]
    n = 216000
    # Match native forecast bins.
    values = torch.sign(reward) * torch.log1p(reward.abs())
    lo, hi = -np.log1p(0.9), np.log1p(1.1)
    labels = (((values - lo) / (hi - lo)) * 256).floor().long().clamp(0, 255).flatten()
    unique = labels[:n].unique()
    assert torch.isin(labels[n:], unique).all()
    y = torch.searchsorted(unique, labels)
    results = {}
    for code in ["before", "sensory", "post", "difference", "post_pair"]:
        v = {
            "before": before,
            "post": post,
            "difference": post - before,
            "sensory": sensory,
            "post_pair": torch.cat([before, post], 2),
        }[code]
        x = v.flatten(0, 1).float()
        x = (x - x[:n].mean(0)) / x[:n].std(0).clamp_min(1.0e-4)
        for seed in (238, 239):
            torch.manual_seed(seed)
            layer = nn.Sequential(nn.Linear(x.shape[-1], 128), nn.SiLU(), nn.Linear(128, len(unique)))
            opt = torch.optim.AdamW(layer.parameters(), lr=0.003)
            for epoch in range(10):
                for j in torch.randperm(n).split(1024):
                    opt.zero_grad(set_to_none=True)
                    loss = F.cross_entropy(layer(x[j]), y[j])
                    loss.backward()
                    opt.step()
            with torch.no_grad():
                v = layer(x[n:])
                truth = y[n:]
                ce = F.cross_entropy(v, truth, reduction="none")
                hit = (v.argmax(1) == truth).float()
                subset = reward[216:].flatten()
                d = {}
                for name, mask in [
                    ("all", torch.ones_like(hit, dtype=torch.bool)),
                    ("negative", subset < 0),
                    ("positive", subset > 0),
                    ("zero", subset == 0),
                ]:
                    d[name] = dict(n=int(mask.sum()), hit=float(hit[mask].mean()), nll=float(ce[mask].mean()))
                results.setdefault(code, []).append(d)
                print(
                    code,
                    seed,
                    d["all"]["nll"],
                    d["negative"]["hit"],
                    d["positive"]["hit"],
                    round(time.monotonic() - clock),
                    flush=True,
                )
    (p / "decodability.json").write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    run()
