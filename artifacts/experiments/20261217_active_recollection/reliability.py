"""Reliability of individual witnesses at a calibrated location, versus a learned age prior."""

from .core import (
    np,
    torch,
    OLD,
    LASTDIR,
    LAST,
    mod,
    D,
    Q,
    S,
    C,
    world,
    cat,
    RUN,
    save,
    log,
    write,
    se,
    guard,
    time,
    sys,
    exists,
    SEEDS,
)
from .associate import geo
from .acquire import capture
from copy import deepcopy
from torch import nn
from torch.nn import functional as F

T = 32


def prepare(role):
    m, cfg, split = world("cpu")
    src = capture.source(role, split)
    eps, off, tape, *_ = src
    L = dict(np.load(S.LABELS / f"s0_{'dev' if role == 'dev' else 'train'}_labels.npz"))
    idx = {(s, slot_id): j for j, (s, slot_id) in enumerate(zip(L["ep_shard"], L["ep_slot"]))}
    refs = [idx[(q.shard, q.slot)] for q in eps]
    grids = Q.G.episode_grids(L)
    ge = geo
    similarity = np.load(LASTDIR / "run/affinity.npz")["score"]
    slots = ge["cells"]
    temporal = mod(LAST + "temporal")
    ids = np.unique(OLD.data(role + "_panel")["rows"][:, 0])
    tic = time.monotonic()
    for lo in range(0, len(ids), 64):
        name = f"rel_{role}_{lo:04d}"
        if exists(name):
            continue
        guard()
        group = []
        for i in ids[lo : lo + 64]:
            q = eps[i]
            n = min(q.T, 256)
            pos = D.position(cfg["memory"]["sensor"], q, np.arange(n)).astype(int)
            cur, ix, p, count = temporal.groups(pos, ge["offset"])
            if len(cur) == 0:
                continue
            t, k = np.divmod(cur, len(slots))
            loc = pos[t] + ge["offset"][k]
            jj = np.arange(1 - T, 1)[None] + np.cumsum(count)[:, None] - 1
            valid = jj >= (np.cumsum(count) - count)[:, None]
            past, old = np.divmod(p[jj.clip(min=0)], len(slots))
            gap = t[:, None] - past
            assert gap[valid].min() > 8
            np.testing.assert_array_equal(
                (pos[past] + ge["offset"][old])[valid], np.repeat(loc, np.minimum(count, T), axis=0)
            )
            image = torch.tensor(D.frames_of(q, 0, n - 1))
            out = [m.perception.periphery(x) for x in image.split(64)]
            x, v = [torch.cat(a).detach().numpy() for a in zip(*out)]
            fx = tape[off[i] : off[i] + n]
            cover = C.WIN[((fx[:, 0] - 1) * 7 + (fx[:, 1] - 1)).astype(int)].numpy()
            item = grids[refs[i]]
            kind = item["view"][:n].reshape(n, -1)
            occluded = item["grid"][:n].reshape(n, -1) != 0
            inbounds = ((loc + item["pos"][0] >= 0) & (loc + item["pos"][0] < 64)).all(1)
            earlier = kind[past, slots[old]].astype(int)
            covered = occluded[past, slots[old]]
            match = similarity[k[:, None], old].astype("f")
            context = np.stack([np.log(np.maximum(gap, 1)), (match - 1) * 1000], -1)
            gaze = (cover[past] == slots[old][..., None]).any(-1)
            evidence = np.concatenate([x[past, slots[old]], v[past], gaze[..., None]], -1)
            data = dict(
                ep=np.full(len(t), i),
                t=t,
                slot=slots[k],
                count=count,
                valid=valid,
                evidence=evidence.astype("f2"),
                features=context.astype("f"),
                truth=x[t, slots[k]].astype("f2"),
                lamp=v[t].astype("f2"),
                value=kind[t, slots[k]].astype(int),
                clear=inbounds & ~occluded[t, slots[k]],
                past=earlier,
                blocked=covered,
                pose=old,
                lag=gap[:, -1],
            )
            group.append(data)
        save(name, **cat(group))
        if lo % 256 == 0:
            log(role, lo, len(ids), round(time.monotonic() - tic, 1))


def sample(role):
    rows = cat([dict(np.load(p)) for p in sorted(RUN.glob(f"rel_{role}_????.npz"))])
    known = rows["valid"]
    rows["evidence"][~known] = 0
    rows["features"][~known] = 0
    return rows


class Read(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.age = nn.Linear(2, 1, bias=False)
        nn.init.zeros_(self.age.weight)
        self.h = nn.Sequential(nn.Linear(25, 32), nn.SiLU())
        self.rank = nn.Sequential(nn.Linear(64, 24), nn.SiLU(), nn.Linear(24, 1))
        nn.init.zeros_(self.rank[-1].weight)
        nn.init.zeros_(self.rank[-1].bias)

    def forward(self, data, j, condition="full"):
        x = data["evidence"][j].float()
        u = data["valid"][j]
        time = self.age(data["features"][j]).squeeze(-1)
        if self.mode == "all" or self.mode == "content":
            a = x.clone()
            if condition == "hidden":
                a[:, :, 24] = 0
            if condition == "blind":
                a *= 0
            z = self.h(a)
            summary = (z * u[:, :, None]).sum(1, keepdim=True) / u.sum(1)[:, None, None]
            if self.mode == "content":
                summary = summary * 0
            time = time + self.rank(torch.cat([z, summary.expand_as(z)], -1)).squeeze(-1)
        p = time.masked_fill(~u, -torch.inf).softmax(1)
        return (p[:, :, None] * x).sum(1), p


def learn(d, v, mode, s):
    torch.manual_seed(s)
    net = Read(mode)
    fit = nn.MSELoss()
    opt = torch.optim.AdamW(
        [
            dict(params=net.age.parameters(), lr=0.035),
            dict(params=net.h.parameters(), lr=0.002),
            dict(params=net.rank.parameters(), lr=0.002),
        ],
        weight_decay=0.002,
    )
    best = np.inf
    hist = []
    gen = torch.Generator().manual_seed(s)
    for ep in range(18):
        for j in torch.randperm(len(d["truth"]), generator=gen).split(512):
            opt.zero_grad(set_to_none=True)
            y = net(d, j)[0][:, :16]
            loss = fit(y, d["truth"][j].float())
            loss.backward()
            opt.step()
        with torch.no_grad():
            q = torch.cat([net(v, j)[0][:, :16] for j in torch.arange(len(v["truth"])).split(512)])
            err = float(fit(q, v["truth"].float()))
            hist.append(err)
            if err < best:
                best = err
                state = deepcopy(net.state_dict())
                at = ep
            if ep - at >= 4:
                break
    log(mode, s, at, best, state["age.weight"].numpy())
    torch.save(dict(state=state, loss=hist, epoch=at), RUN / f"reliable_{mode}_{s}.pt")


def tensors(d):
    return {k: torch.tensor(d[k]) for k in ("truth", "features", "valid", "evidence")}


def fit():
    x = sample("train")
    v = tensors(sample("valid"))
    torch.manual_seed(41268)
    # Train an independent semantic reader only on actual clear observations in TRAIN.
    u = np.flatnonzero(x["clear"])
    z = torch.from_numpy(np.c_[x["truth"][u], x["lamp"][u]]).float()
    y = torch.tensor(x["value"][u])
    probe = nn.Sequential(nn.Linear(24, 96), nn.SiLU(), nn.Linear(96, 17))
    opt = torch.optim.AdamW(probe.parameters(), lr=0.004)
    for epoch in range(12):
        for j in torch.randperm(len(y)).split(512):
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(probe(z[j]), y[j])
            loss.backward()
            opt.step()
    torch.save(probe.state_dict(), RUN / "rel_probe.pt")
    # Same uniform subset across conditions.
    take = np.random.default_rng(81915).choice(len(x["ep"]), 80000, replace=False)
    d = tensors({k: v[take] for k, v in x.items()})
    del x
    for mode in ("age", "content", "all"):
        for s in SEEDS:
            if not (RUN / f"reliable_{mode}_{s}.pt").exists():
                learn(d, v, mode, s)


@torch.no_grad()
def score():
    x = sample("dev")
    d = tensors(x)
    y = x["truth"].astype("f")
    e = x["ep"]
    probe = nn.Sequential(nn.Linear(24, 96), nn.SiLU(), nn.Linear(96, 17))
    probe.load_state_dict(torch.load(RUN / "rel_probe.pt", weights_only=True))
    valid = x["valid"]
    calm = valid & ~x["blocked"]
    col = np.where(calm, np.arange(T)[None], -1).max(1)
    certain = col >= 0
    label = x["value"]
    same = x["past"][np.arange(len(e)), col] == label
    prior = (calm & (x["past"] != label[:, None])).any(1)
    keep = x["clear"] & certain
    occluded = x["blocked"][:, -1]
    latest = np.zeros_like(valid, dtype="f")
    latest[:, -1] = 1
    changed = keep & ~occluded & same & prior
    older = keep & occluded & same
    masks = dict(
        any=np.ones(len(e), bool),
        clear=x["clear"],
        occlusion=older,
        witnessed=changed,
        unknown=keep & ~same,
        stable=keep & same & ~prior & ~occluded,
        shared=changed
        & (calm & (x["past"] != label[:, None]) & (x["pose"] == x["pose"][:, -1, None])).any(1),
        long=keep & (x["lag"] > 64),
    )
    feature = d["evidence"].float()

    def decode(v):
        return probe(v.float()).argmax(1).numpy() == label

    z = dict(factual=dict(correct=decode(torch.tensor(np.c_[y, x["lamp"]])), mse=np.zeros(len(y))))
    for mode in ("age", "latest", "average", "content", "all", "no_gaze", "blind"):
        if mode == "latest":
            weights = latest
        elif mode == "average":
            weights = valid / valid.sum(1, keepdims=True)
        else:
            key = "all" if mode in ("blind", "no_gaze") else mode
            cond = dict(no_gaze="hidden", blind="blind").get(mode, "full")
            p = []
            for s in SEEDS:
                net = Read(key)
                net.load_state_dict(torch.load(RUN / f"reliable_{key}_{s}.pt", weights_only=True)["state"])
                p.append(torch.cat([net(d, j, cond)[1] for j in torch.arange(len(y)).split(512)]))
            weights = torch.stack(p).mean(0).numpy()
        pred = torch.bmm(torch.tensor(weights).float()[:, None], feature)[:, 0]
        z[mode] = dict(
            correct=decode(pred[:, :24]),
            mse=((pred[:, :16].numpy() - y) ** 2).mean(1),
            mass=weights[:, -1],
            old_occupant=np.sum(weights * x["blocked"], 1),
        )
    results = {}
    for k, mask in masks.items():
        out = {}
        for name, v in z.items():
            out[name] = {m: se(e, f, mask, z["age"][m]) for m, f in v.items()}
        results[k] = out
        log(
            k,
            int(mask.sum()),
            [(j, round(v["correct"]["mean"], 4)) for j, v in out.items()] if mask.any() else [],
        )
    write("witness", results)
    save("witness", ep=e, **masks, **{j + "_" + k: v for j, row in z.items() for k, v in row.items()})


if __name__ == "__main__":
    if "--score" not in sys.argv:
        with torch.no_grad():
            for role in ("valid", "train", "dev"):
                prepare(role)
        fit()
    score()
