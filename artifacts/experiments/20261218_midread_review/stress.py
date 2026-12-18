"""More calibration examples. No slot hints. Score only access, never train the world."""

import json
import numpy as np
import torch
from torch import nn
from probe import DATA, A, ROOT

torch.set_num_threads(3)
torch.set_num_interop_threads(1)


def assemble(kind):
    out = []
    for g in [0, 1, 2, 3, 9, 10, 11, 12]:
        d = dict(np.load(A / f"run/logged{g}.npz"))
        if kind == "periphery":
            x = np.load(DATA / f"{g}_p.npy", mmap_mode="r")
        else:
            x = np.load(ROOT / "run" / f"features{g}.npy", mmap_mode="r")[:, :, int(kind == "full")]
        if g < 4:
            times = d["time"][:, ::5]
            a = x[np.arange(24)[:, None], times].reshape(-1, np.prod(x.shape[2:]))
            y = np.stack([d["raw"][:, ::5], d["food"][:, ::5]], -1).reshape(-1, 2)
            out.append((a, y))
        else:
            events = json.loads((A / "laws.json").read_text())["batches"][str(g)]["strict"]
            t = np.array([e["source"] for e in events])
            col = np.array([e["world"] % 24 for e in events])
            times = d["time"][col, t]
            a = x[col[:, None], times[:, None] + np.arange(2)].reshape(len(t), 2, -1)
            out.append((a, np.array([int(e["tag"] != "drink") for e in events])))

    def combine(arms, i):
        return torch.tensor(
            np.concatenate([o[i] for o in arms]), dtype=torch.float32 if i == 0 else torch.long
        )

    return combine(out[:4], 0), combine(out[:4], 1), combine(out[4:], 0), combine(out[4:], 1)


def measure(kind, d):
    x, y, q, slot = assemble(kind)
    std, avg = torch.std_mean(x, dim=0)
    x.sub_(avg).div_(std.clamp_min(1.0e-6))
    q.sub_(avg).div_(std.clamp_min(1.0e-6))
    f = x.shape[-1]
    assert len(x) == 96000 and len(q) == 752
    target = nn.functional.one_hot(y, 10).float().flatten(1)
    prior = target.mean(0)
    s = torch.zeros(f, f, dtype=torch.float64)
    t = torch.zeros(f, 20, dtype=torch.float64)
    for a, b in zip(x.split(4096), target.split(4096)):
        s += a.double().T @ a.double()
        t += a.double().T @ (b - prior).double()
    s.diagonal().add_(len(x) * 1e-4)
    coef = torch.linalg.solve(s, t).float()

    def save(key, out):
        scores = out.unflatten(-1, (2, 10))[torch.arange(len(q)), :, slot].argmax(-1).numpy()
        d[kind + "_" + key] = scores
        print(kind, key, round(np.mean(scores[:, 1] - scores[:, 0] == d["delta"]), 4), flush=True)

    save("ridge", q @ coef + prior)
    for seed in (1812, 1813):
        torch.manual_seed(seed)
        m = nn.Sequential(nn.Linear(f, 128), nn.GELU(), nn.Linear(128, 20))
        opt = torch.optim.AdamW(m.parameters(), lr=0.002)
        for _ in range(6):
            for row in torch.randperm(len(x)).split(512):
                loss = nn.functional.cross_entropy(m(x[row]).reshape(-1, 10), y[row].flatten())
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        with torch.no_grad():
            save("mlp" + str(seed), m(q))


def report(d):
    world = d["world"]
    _, inv = np.unique(world, return_inverse=True)
    _, idx = np.unique(np.stack([world, d["source"]], 1), axis=0, return_index=True)
    weights = np.random.default_rng(18121813).multinomial(48, np.full(48, 1 / 48), 10000)
    assert len(np.unique(inv)) == 48
    counts = weights @ np.bincount(inv)

    def boot(y):
        vec = weights @ np.bincount(inv, weights=y)
        return dict(
            mean=float(y.mean()),
            ci95=np.quantile(vec / counts, [0.025, 0.975]).tolist(),
            distinct=float(y[idx].mean()),
        )

    rec = {}
    v = {}
    for k, a in d.items():
        if a.ndim != 2:
            continue
        ok = (a[:, 1] - a[:, 0]) == d["delta"]
        rec[k] = dict(
            pre=float((a[:, 0] == d["before"]).mean()), post=float((a[:, 1] == d["after"]).mean()), **boot(ok)
        )
        v[k] = ok
    for kind in ["full", "sensory", "periphery"]:
        score = (v[kind + "_mlp1812"].astype(float) + v[kind + "_mlp1813"]) / 2
        rec[kind + "_mlp"] = boot(score)
        v[kind + "_mlp"] = score
    for k in ["full", "sensory"]:
        rec["periphery_minus_" + k] = boot(v["periphery_mlp"] - v[k + "_mlp"])
    (ROOT / "stress.json").write_text(json.dumps(rec, indent=1) + "\n")


if __name__ == "__main__":
    import sys

    if "--report" in sys.argv:
        report(dict(np.load(ROOT / "stress.npz")))
    else:
        a = np.load(ROOT / "predictions.npz")
        d = {k: a[k] for k in ["world", "source", "delta", "before", "after"]}
        for kind in ["full", "sensory", "periphery"]:
            measure(kind, d)
        np.savez_compressed(ROOT / "stress.npz", **d)
        report(d)
