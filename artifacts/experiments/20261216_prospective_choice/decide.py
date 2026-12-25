"""Matched open-loop plan-value predictors. Observables and simulator outcomes have separate loaders."""

import time
import sys
from copy import deepcopy
from .lab import OUT, torch, np, data, save
from .panels import CTRL
from torch import nn
import torch.nn.functional as F

SEEDS = (4297, 6173, 7817)
METHODS = ("visible", "current", "address", "query")


def files(role):
    return sorted(OUT.glob(f"cache_{role}_????.npz"))


def dataset(role, device="cpu", field=False, limit=0, truth=True):
    design = data(role + "_panel")
    keys = ["index", "p", "b", "record", "g", "v", "fix", "prev", "match", "route", "target", "current"]
    if field:
        keys += ["field"]
    parts = files(role)
    if limit:
        parts = parts[:limit]
    idx = np.concatenate([np.load(f)["index"] for f in parts])
    if not limit:
        np.testing.assert_array_equal(np.sort(idx), np.arange(len(design["rows"])))
    rev = idx.argsort()
    out = {}
    for k in keys:
        # mmap-sized chunks, avoid a second full copy of future maps.
        if k == "index":
            continue
        tmp = None
        at = 0
        for f in parts:
            with np.load(f) as z:
                x = z[k]
            if tmp is None:
                tmp = torch.empty((len(idx), *x.shape[1:]), dtype=torch.from_numpy(x).dtype)
            tmp[at : at + len(x)] = torch.from_numpy(x)
            at += len(x)
        dest = torch.empty_like(tmp, device=device)
        for i in np.array_split(np.arange(len(idx)), max(1, len(idx) // 512)):
            dest[int(i[0]) : int(i[-1]) + 1] = tmp[rev[i]].to(device)
        out[k] = dest
        del tmp
    rows = idx[rev]
    out["ids"] = torch.tensor(rows, device=device)
    out["rows"] = torch.tensor(design["rows"][rows], device=device)
    if truth:
        from .engine import load

        g = load(role)
        live = (g["dead"].cumsum(-1) - g["dead"]) == 0
        r = g["reward"] * live
        moved = g["steps"].any(-1) & live
        for k, v in dict(
            total=(r * 0.997 ** np.arange(5)).sum(-1).mean(-1), rw=r.mean(-2), move=moved.mean(-2)[:, :, :4]
        ).items():
            out[k] = torch.tensor(v[rows], device=device, dtype=torch.float32)
    return out


def mlp(a, b):
    return nn.Sequential(nn.Linear(a, b), nn.LayerNorm(b), nn.SiLU())


class Planner(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.register_buffer("plans", torch.tensor(CTRL, dtype=torch.long))
        self.register_buffer("mask", torch.tensor(data("geometry")["visible"], dtype=torch.float32))
        self.act = nn.Embedding(18, 12)
        self.rec = nn.Linear(256, 4)
        self.store = nn.Linear(64, 4)
        self.obs = mlp(81 * 16 + 9 * 64 + 8 + 2, 128)
        self.global_ = mlp(256 + 128 + 8 * 12 + 81 * 8, 160)
        self.visual = mlp(16, 32)
        self.decision = mlp(160 + 5 * 12 + 5 * 33, 128)
        self.value = mlp(64, 32)
        self.query = nn.Linear(128, 2 * (64 + 81))
        self.pool = mlp(128, 64)
        self.combine = nn.Sequential(mlp(128 + 64 + 2, 160), nn.Dropout(0.1), mlp(160, 96), nn.Linear(96, 10))

    def forward(self, d, i, intervention="full"):
        a = self.act(self.plans).flatten(1)
        raw = torch.cat([d[k][i].flatten(1).float() for k in ("p", "g", "v", "fix")], 1)
        rec = self.rec(d["record"][i].float()).flatten(1)
        current = self.store(F.layer_norm(d["current"][i].float(), (64,))).flatten(1)
        if self.mode == "visible":
            current = torch.zeros_like(current)
        x = self.global_(
            torch.cat(
                [d["b"][i].float(), self.obs(raw), self.act(d["prev"][i].long()).flatten(1), rec, current], 1
            )
        )
        route = self.visual(d["route"][i].float())
        base = self.decision(
            torch.cat(
                [
                    x[:, None].expand(-1, 8, -1),
                    a[None].expand(len(i), -1, -1),
                    route.flatten(2),
                    self.mask[None].expand(len(i), -1, -1),
                ],
                2,
            )
        )
        mem = x.new_zeros((len(i), 8, 64))
        flags = x.new_zeros((len(i), 8, 2))
        if self.mode in ("address", "query") and intervention != "empty":
            t = d["target"][i].float()
            keep = d["match"][i]
            if intervention == "shift":
                # Exchange plans with the same nominal duration and route type within the exact same root.
                alt = torch.arange(8, device=i.device) ^ 1
                t, keep = t[:, alt], keep[:, alt]
            flags = keep.float()
            if self.mode == "address":
                val = F.layer_norm(t, (64,))
                if intervention == "zero":
                    val = val * 0.0
                mem = (self.value(val) * flags[..., None]).flatten(2)
            else:
                field = d["field"][i].float()
                if intervention == "shift":
                    field = field[:, alt]
                keys = F.layer_norm(field[..., :64], (64,)) * field[..., 64:]
                if intervention == "zero":
                    keys = keys * 0.0
                h, p = self.query(base).unflatten(-1, (2, 145)).split((64, 81), -1)
                w = ((h @ keys.transpose(-1, -2)) / 8 + p).softmax(-1)
                mem = self.pool((w @ keys).flatten(2))
            if intervention == "flags":
                mem = mem * 0.0
        return self.combine(torch.cat([base, mem, flags], 2))


def centered(v):
    return v - v.mean(1, keepdim=True)


def objective(y, d, i):
    total = d["total"][i]
    r = y[:, :, 0] - total
    return (
        centered(r).square().mean()
        + 0.25 * r.square().mean()
        + 0.5 * (y[:, :, 1:6] - d["rw"][i]).square().mean()
        + 0.1 * (y[:, :, 6:].sigmoid() - d["move"][i]).square().mean()
    )


@torch.no_grad()
def predict(net, d, arm="full"):
    net.eval()
    return torch.cat([net(d, i, arm) for i in torch.arange(len(d["ids"]), device=d["b"].device).split(128)])


def training(tr, val, mode, seed, epochs=22, factory=Planner):
    start = time.monotonic()
    dev = tr["b"].device
    torch.manual_seed(seed)
    net = factory(mode).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.01)
    gen = torch.Generator(device=dev).manual_seed(seed + 1)
    history = []
    best = float("inf")
    for it in range(epochs):
        net.train()
        train = []
        for idx in torch.randperm(len(tr["ids"]), generator=gen, device=dev).split(128):
            opt.zero_grad(set_to_none=True)
            y = net(tr, idx)
            loss = objective(y, tr, idx)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            train.append(loss.detach())
        pred = predict(net, val)[:, :, 0]
        mse = centered(pred - val["total"]).square().mean().item()
        rew = val["total"].gather(1, pred.argmax(1, keepdim=True))[:, 0]
        record = [
            it + 1,
            torch.stack(train).mean().item(),
            mse,
            float(rew[val["rows"][:, 2] == 0].mean()),
            float(rew.mean()),
        ]
        history.append(record)
        if mse < best:
            best = mse
            winner = it
            params = deepcopy(net.state_dict())
        if it in (0, 4, 9, 14, 19):
            print(mode, seed, record, round(time.monotonic() - start, 2), flush=True)
        if it - winner >= 5:
            break
    net.load_state_dict(params)
    print("best", mode, seed, history[winner], round(time.monotonic() - start, 1), flush=True)
    return net, history, winner


def fit(modes, smoke=False, device="cpu"):
    heavy = "query" in modes
    val = dataset("valid", device, heavy, 5 if smoke else 0)
    tr = dataset("valid" if smoke else "train", device, heavy, 12 if smoke else 0)
    print("samples", tr["rows"].shape, val["rows"].shape, flush=True)
    for seed in SEEDS[:1] if smoke else SEEDS:
        for mode in modes:
            path = OUT / f"fit_{mode}_{seed}.pt"
            if not smoke and path.exists():
                continue
            net, h, j = training(tr, val, mode, seed, 2 if smoke else 22)
            if not smoke:
                save(f"validation_{mode}_{seed}", out=predict(net, val).cpu().numpy())
                temp = path.with_suffix(".tmp")
                torch.save(dict(state=net.cpu().state_dict(), history=h, best=j), temp)
                temp.replace(path)


if __name__ == "__main__":
    fit(
        [k for k in sys.argv if k in METHODS] or METHODS,
        "--smoke" in sys.argv,
        "cuda" if "--cuda" in sys.argv else "cpu",
    )
