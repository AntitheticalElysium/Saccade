"""A diagnostic with learned access to the whole carried state, trained on pair assignment alone.
No world or actor gradient. The counterfactual walks never enter training or stopping.
"""

import json, time, sys, math
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import all_state as A
from native import GROUPS
from evidence import interval
import decode

HOME = Path(__file__).parent.resolve()


def listfiles(k):
    root = A.location(k)
    table = []
    for j, group in enumerate(("train", "early", "dev")):
        for g in GROUPS[group]:
            _, mask, *_ = A.questions(g)
            for b in range(24):
                f = root / f"{g}-{b}.npz"
                if mask[b].sum() == 0:
                    continue
                assert f.exists(), f
                table.append((j, f, int(mask[b].any(-1).sum())))
    return root, table


def collect(k, name):
    root, table = listfiles(k)
    sizes = np.bincount([q for q, f, c in table], weights=[c for q, f, c in table]).astype(int)
    offsets = np.cumsum([0, *sizes, 1361])
    assert sizes.tolist() == [6863, 518, 2777]
    shape = (int(offsets[-1]),) + ((24, 64, 64) if name == "mat" else (256,))
    file = root / (name + ".npy")
    tmp = file.with_suffix(".tmp")
    data = np.lib.format.open_memmap(
        tmp, mode="w+", shape=shape, dtype="float16" if name == "mat" else "float32"
    )
    points = np.zeros((shape[0], 15, 6, 2), np.float32)
    ages = np.zeros(shape[0], int)
    series = offsets[:-1].copy()
    valid = []
    swap = []
    tests = []
    for split, f, count in table:
        with np.load(f) as x:
            row = series[split]
            series[split] += count
            data[row : row + count] = x[name]
            i, j = x["col"].T
            owner = x["owner"] + row
            tag = i * (11 - i) // 2 + j - i - 1
            assert len(np.unique(np.stack([owner, tag], 1), axis=0)) == len(tag)
            v = x["bearing"].copy()
            v /= np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-6)
            points[owner, tag, i] = v
            points[owner, tag, j] = -v
            if split == 2:
                valid.extend((int(x["episode"]), int(q), int(u)) for q, u in zip(owner, tag))
                if "ctr" not in x:
                    continue
                which = x["ctr"]
                take = series[3] + np.arange(len(which))
                data[take] = x["alt_" + name]
                series[3] += len(which)
                points[take, tag[which]] = points[owner[which], tag[which]]
                swap.extend(
                    (int(x["episode"]), int(q), int(u), int(m), int(b))
                    for q, u, m, b in zip(owner[which], tag[which], take, x["never"])
                )
                tests.append(x["change"])
    assert np.array_equal(series, offsets[1:]) and len(valid) == 5979 and len(swap) == 1361
    data.flush()
    del data
    tmp.replace(file)
    np.savez(
        root / "paired.npz",
        truth=points,
        dev=np.asarray(valid),
        twins=np.asarray(swap),
        ranges=offsets,
        sensitivity=np.concatenate(tests, 1),
    )
    print(name, offsets, flush=True)


def lens(k, name):
    root = A.location(k)
    if not (root / (name + ".npy")).exists():
        collect(k, name)
    z = dict(np.load(root / "paired.npz"))
    x = np.load(root / (name + ".npy"), mmap_mode="c")
    return torch.from_numpy(x), z


class Reader(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        if kind == "mat":
            self.u = nn.Parameter(torch.randn(24, 64, 8) / 8)
            self.v = nn.Parameter(torch.randn(24, 64, 6) / 8)
        width = 24 * 8 * 6 if kind == "mat" else 256
        self.output = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, 192),
            nn.ELU(),
            nn.Dropout(0.15),
            nn.Linear(192, 128),
            nn.ELU(),
            nn.Linear(128, 12),
        )

    def forward(self, x):
        if self.kind == "mat":
            x = ((self.u.mT @ x) @ self.v).flatten(1)
        return self.output(x).reshape(len(x), 6, 2)


def batch_stats(x, n):
    vec = torch.zeros(x.shape[1:], dtype=torch.float64)
    sq = vec.clone()
    for z in x[:n].split(64):
        batch = z.float()
        vec += batch.sum(0)
        sq += batch.square().sum(0)
    mean = vec / n
    return mean.float(), ((sq / n - mean**2).clamp_min(0.0001) ** 0.5).float()


def score(pred, targets):
    a = (pred[:, None] * targets).sum((-1, -2))
    picked = targets.square().sum((-1, -2)) > 0
    return a, picked


def fit(x, z, kind, seed, mu, sigma):
    torch.manual_seed(seed)
    model = Reader(kind)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=0.05)
    rng = torch.Generator().manual_seed(seed + 887)
    truth = torch.from_numpy(z["truth"])
    _, n, m, dev, L = z["ranges"]
    normalize = lambda batch: ((batch.float() - mu) / sigma).clamp(-8, 8)
    best = None
    trace = []
    tic = time.monotonic()
    epochs = 17
    for epoch in range(epochs):
        model.train()
        losses = []
        for j in torch.randperm(n, generator=rng).split(96):
            margins, ok = score(model(normalize(x[j])), truth[j])
            err = F.softplus(-margins[ok]).mean()
            opt.zero_grad(set_to_none=True)
            err.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            losses.append(err.item())
        model.eval()
        with torch.no_grad():
            pred = torch.cat([model(normalize(v)) for v in x[n:m].split(96)])
            margin, ok = score(pred, truth[n:m])
            loss = float(F.softplus(-margin[ok]).mean())
            if best is None or loss < best[0]:
                best = loss, epoch, {k: q.clone() for k, q in model.state_dict().items()}
            trace.append([np.mean(losses), loss])
            if epoch in (0, 2, 6, 10, 16):
                print(kind, seed, epoch, np.round(trace[-1], 5), round(time.monotonic() - tic, 1), flush=True)
        opt.param_groups[0]["lr"] = 0.0001 + 0.0007 * (1.0 + math.cos((epoch + 1) * math.pi / epochs))
    model.load_state_dict(best[2])
    model.eval()
    with torch.no_grad():
        pred = torch.cat([model(normalize(v)) for v in x[m:].split(96)])
        out, _ = score(pred, truth[m:])
    data = np.zeros((L, 15), np.float32)
    data[m:] = out.numpy()
    return data, dict(best=best[1] + 1, first=trace[0], last=trace[-1], loss=best[0])


def results(z, score, models):
    out = {"train_summary": models}
    games, q, i = z["dev"].T
    wins = score[:, q, i] > 0
    out["ordinary"] = interval(wins.mean(0), games)
    out["ordinary_seeds"] = wins.mean(1).tolist()
    games, q, i, k, never = z["twins"].T
    a = score[:, q, i]
    b = score[:, k, i]
    for label, select in [("all", games > 0), ("never_asked", never > 0)]:
        hit = lambda y: (y > 0) + 0.5 * (y == 0)
        pooled = lambda v: interval(v[:, select].mean(0), games[select])
        diff = z["sensitivity"][:, select]
        both = (a > 0) & (b < 0)
        y = (hit(a) + hit(-b)) / 2
        out[label] = dict(
            n=int(select.sum()),
            walks=len(np.unique(games[select])),
            balanced=pooled(y),
            both=pooled(both),
            switched=pooled(a * b < 0),
            direction=pooled((a - b) * 0.5),
            balanced_fits=y[:, select].mean(1).tolist(),
            median_relative_change=np.median(diff, axis=1).tolist(),
        )
    return out


def run(k, arms):
    out = {}
    for arm in arms:
        x, z = lens(k, arm)
        mu, sigma = batch_stats(x, z["ranges"][1])
        scores = []
        train = []
        for seed in decode.SEEDS:
            p, m = fit(x, z, arm, seed, mu, sigma)
            scores.append(p)
            train.append(m)
        tab = results(z, np.stack(scores), train)
        out[arm] = tab
        np.savez(A.location(k) / f"prediction_{arm}.npz", score=np.stack(scores))
        print(arm, tab["ordinary"], tab["never_asked"], flush=True)
        del x
    (HOME / f"full_state{k}.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    run(int(sys.argv[1]), sys.argv[2:] or ["out", "mat"])
