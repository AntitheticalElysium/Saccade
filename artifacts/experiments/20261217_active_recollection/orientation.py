"""Cue-directed re-fixation on actual observed scenes. No category supervision or aim labels during learning."""

from .core import (
    torch,
    np,
    Q,
    S,
    log,
    time,
    write,
    save,
    load,
    guard,
    C,
    LASTDIR,
    world,
    RUN,
    se,
)
from .associate import dataset, geo, COL, CELLS
from torch import nn
import torch.nn.functional as F
from copy import deepcopy

arms = ["sight", "recent", "clock", "spatial", "all", "retrieval"]


def source(role):
    return dataset.dataset(role, "actor")


def align(role):
    d = source(role)
    e, t = d["ep"].numpy(), d["t"].numpy()
    a = np.where((e[1:] == e[:-1]) & ((t[1:] - t[:-1]) == 3))[0]
    delta = d["pos"][a + 1].numpy() - d["pos"][a].numpy()
    offset = geo["offset"]
    cells = geo["cells"]
    # Same sensor slot in external space at two times.
    box = np.zeros((17, 17), int) - 1
    box[tuple((offset + 8).T)] = np.arange(len(offset))
    idx = box[tuple(np.moveaxis(offset[None] - delta[:, None] + 8, -1, 0))]
    rng = np.random.default_rng(78052 + len(a))
    target = np.where(idx >= 0, rng.random(idx.shape), -1).argmax(1)
    slot = idx[np.arange(len(a)), target]
    assert slot.min() >= 0
    np.testing.assert_array_equal(offset[slot] + delta, offset[target])
    cue = d["p"][a + 1, cells[slot]].numpy()
    if role == "train":
        which = rng.permutation(len(a))[:40000]
        a, target, cue = a[which], target[which], cue[which]
    return dict(row=a, cue=cue, truth=target)


def scenes():
    d = source("dev")
    eps = d["ep"].numpy()
    ts = d["t"].numpy()
    q = np.load(LASTDIR / "run/fresh_dev.npz")
    q["start"]
    last = q["end"]
    select = np.flatnonzero((q["label"] == last) & (q["label"] >= 2))
    r = np.random.default_rng(170381)
    select = r.permutation(select)
    ix = select[np.unique(q["row"][select], return_index=True)[1]]
    ids = q["row"][ix]
    targets = q["label"][ix]
    records = {k: (v, w) for k, v, w in zip(ids, targets, q["cell"][ix])}
    # Ordinary sample is the same stochastic one-in-three history subsample as the earlier actor.
    L = dict(np.load(S.LABELS / "s0_dev_labels.npz"))
    grid = np.zeros((len(eps), 63), np.int16) - 1
    off = np.r_[0, np.cumsum(L["ep_T"].astype(int) + 1)]
    for e, item in enumerate(Q.G.episode_grids(L)):
        u = np.flatnonzero(eps == e)
        g = item["grid"].reshape(-1, 63)[ts[u]]
        x = item["view"].reshape(-1, 63)[ts[u]]
        grid[u] = np.where((g == 0) & (np.arange(63) != 31), x, -1)
    pool = load("cues")

    def good(t):
        return t > 1 and pool["count"][t] > 0

    rows = []
    for e in np.unique(eps):
        for i in r.permutation(np.where(eps == e)[0]):
            possible = [k for k in np.unique(grid[i]) if good(k)]
            if len(possible):
                label = r.choice(possible)
                rows.append([i, label, r.choice(np.where(grid[i] == label)[0]), 0])
                break
    for i, (value, slot) in records.items():
        if good(value):
            rows.append([i, value, slot, 1])
    row, kind, slot, ret = np.asarray(rows).T
    assert np.all(grid[row, slot] == kind)
    where = grid[row[:, None], CELLS] == kind[:, None]
    at = d["new_time"][row[:, None], COL].numpy()
    old = (at >= 0) & (ts[row, None] - at > 8)
    cue = pool["values"][kind, r.integers(64, size=len(row))]
    return dict(
        row=row,
        kind=kind,
        slot=slot,
        ret=ret,
        matching=where,
        old=old,
        cue=cue,
        ep=eps[row],
        dark=L["s_light"][off[eps[row]] + ts[row]] < 0.5,
    )


class Key(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.arm = arm
        self.phi = nn.Sequential(nn.Linear(98, 64), nn.LayerNorm(64), nn.SiLU(), nn.Linear(64, 32))
        self.cue = nn.Sequential(nn.Linear(16, 64), nn.LayerNorm(64), nn.SiLU(), nn.Linear(64, 32))
        self.logit = nn.Parameter(torch.tensor(2.5))

    def forward(self, d, idx, rng, tau, control=None):
        p, r, a, z, dur, y = [d[k][idx].float() for k in ("x", "history", "address", "feature", "age", "cue")]
        p = tau * p + (1 - tau) * torch.randn(p.shape, generator=rng)
        if self.arm == "retrieval":
            p = p * 0
        if self.arm not in ("recent", "clock", "all"):
            r = r * 0
        if self.arm in ("sight", "recent"):
            a = a * 0
            dur = dur * 0
        if self.arm not in ("spatial", "all", "retrieval"):
            z = z * 0
        if control == "empty":
            z = z * 0
        if control == "exchange":
            other = z.flip(1)
            z = torch.where((a * a.flip(1)).bool(), other, z)
        v = self.phi(torch.cat([p, r, a, z, dur], -1))
        u = self.cue(y)
        return (F.normalize(v, dim=2) * F.normalize(u, dim=1)[:, None]).sum(-1) * self.logit.exp().clamp(
            max=100
        )


def feats(role, x, lin):
    d = source(role)
    row = x["row"]
    px = d["p"][row[:, None], CELLS].float()
    rec = d["rec"][row[:, None], CELLS].float() - px @ lin
    a = d["old_time"][row[:, None], COL].long()
    ages = (d["t"][row, None] - a).float()
    z = d["store"][row[:, None], COL]
    return dict(
        x=px.half(),
        history=rec.half(),
        address=(a >= 0)[:, :, None],
        age=torch.where(a >= 0, ages.log1p() / 5, 0.0)[:, :, None],
        feature=F.layer_norm(z.float(), (64,)).half(),
        cue=torch.tensor(x["cue"]),
        target=torch.tensor(x.get("truth", 0)),
    )


def train(role, seed, tr, va, suffix=""):
    p = RUN / f"orient_{role}_{seed}{suffix}.pt"
    torch.manual_seed(seed)
    net = Key(role)
    if p.exists():
        net.load_state_dict(torch.load(p, weights_only=True, map_location="cpu"))
        return net.eval()
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    gen = torch.Generator().manual_seed(seed + 3)
    best = 1.0e5
    tic = time.monotonic()
    for epoch in range(10):
        net.train()
        for g in torch.randperm(len(tr["cue"])).split(256):
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(net(tr, g, gen, 0.875), tr["target"][g])
            loss.backward()
            opt.step()
        with torch.no_grad():
            net.eval()
            v = torch.Generator().manual_seed(366723)
            scores = torch.cat([net(va, j, v, 0.875) for j in torch.arange(len(va["cue"])).split(512)])
            value = float(F.cross_entropy(scores, va["target"]))
            if value < best:
                best = value
                state = deepcopy(net.state_dict())
                at = epoch
            if epoch - at >= 2:
                break
    torch.save(state, p)
    net.load_state_dict(state)
    log(role, seed, best, at, round(time.monotonic() - tic, 1))
    return net.eval()


def main():
    guard()
    m, _, _ = world("cpu")
    ident = torch.eye(16)
    b = ident[..., None] * m.record.b
    mat = torch.cat([b.real.flatten(1), b.imag.flatten(1)], 1)
    lin = mat @ m.belief.record_in[0].weight.T
    tr = feats("train", align("train"), lin)
    va = feats("valid", align("valid"), lin)
    z = scenes()
    te = feats("dev", z, lin)
    log("samples", len(tr["x"]), len(va["x"]), len(te["x"]))
    overlap = (C.WIN[:, :, None] == torch.tensor(CELLS)).any(1).float()
    truth = torch.tensor(z["matching"])
    can = (truth.float() @ overlap.T) > 0
    results = {}
    for arm in arms:
        models = [train(arm, k, tr, va) for k in [611, 612]]
        for tau in [0.875, 1.0, 0.5]:
            for ctl in ["full", "exchange", "empty"] if arm == "all" else ["full"]:
                pred = []
                with torch.no_grad():
                    for model in models:
                        rng = torch.Generator().manual_seed(731089)
                        q = torch.cat(
                            [model(te, g, rng, tau, ctl) for g in torch.arange(len(truth)).split(256)]
                        )
                        aim = (q.softmax(1) @ overlap.T).argmax(1)
                        pred.append(aim.numpy())
                arr = np.stack(pred)
                results[f"{arm}_{tau}_{ctl}"] = arr
    save("orient", **z, **results)
    ep = z["ep"]
    stats = {}
    single = z["matching"].sum(1) == 1
    for tau in [0.875, 1.0, 0.5]:
        rows = {}

        def ok(arm):
            p = results[f"{arm}_{tau}_full"]
            return can.numpy()[np.arange(len(ep)), p].mean(0)

        acc = ok("all")
        for label, subset in dict(
            ordinary=z["ret"] == 0,
            returns=z["ret"] == 1,
            unique=(z["ret"] == 1) & single,
            dark=(z["ret"] == 1) & z["dark"],
            light=(z["ret"] == 1) & ~z["dark"],
        ).items():
            raw = {k: se(ep, acc, subset, ok(k)) for k in arms}
            for k in ("exchange", "empty"):
                p = results[f"all_{tau}_{k}"]
                raw[k] = se(ep, acc, subset, can.numpy()[np.arange(len(ep)), p].mean(0))
            raw["random"] = se(ep, acc, subset, can.numpy().mean(1))
            rows[label] = raw
            log(tau, label, raw["recent"])
        stats[str(tau)] = rows
    write("orient", stats)


if __name__ == "__main__":
    main()
