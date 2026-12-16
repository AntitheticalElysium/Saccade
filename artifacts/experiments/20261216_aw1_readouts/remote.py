"""Oracle-only sighting access. Natural expert choice and controlled off-screen feasibility have separate targets."""

from .common import C, OUT, np, torch, log, dump, save, measure, guard, archive
from torch import nn
import torch.nn.functional as F
import copy
import sys
from .models import Query

SEEDS = (6121, 6131, 6141)


def input_set(role, small=False):
    group = sorted(OUT.glob("past_" + role + "_????.npz"))
    if small:
        group = group[:20]
    assert len(group) == (20 if small else 31 if role == "dev" else 235)
    z = C.combine([dict(np.load(p)) for p in group])
    if not small:
        q = archive("forks_" + role)["rows"]
        np.testing.assert_array_equal(np.sort(z["idx"]), np.flatnonzero(q[:, 1] < 192))
        np.testing.assert_array_equal(z["query"], q[z["idx"]])
    a = {k: torch.as_tensor(x) for k, x in z.items()}
    for k in ["b", "v", "g", "off", "xy", "age", "p", "fix", "rec"]:
        a[k] = a[k].float()
    code = a["query"]
    a["which"] = code[:, 3:5].long() + 1
    a["natural"] = code[:, 2].long()
    a["choice"] = (a["natural"][:, None] == a["which"]).long().argmax(-1)
    a["acted"] = (a["natural"][:, None] == a["which"]).any(-1)
    a["passable"] = code[:, 5:7].argmax(1).long()
    a["prior"] = F.one_hot(a["prev"].long(), 17).flatten(1).float()
    assert not (a["age"] <= 8).any()
    return a


class Choice(nn.Module):
    def __init__(self, task, use):
        super().__init__()
        self.task = task
        self.use = use
        self.image = nn.Sequential(nn.Linear(81 * 16 + 8 + 9 * 64 + 2, 128), nn.LayerNorm(128), nn.GELU())
        self.base = nn.Sequential(nn.Linear(256 + 136 + 128, 128), nn.GELU(), nn.Dropout(0.15))
        self.read = Query(256, 128, n=81)
        self.action = nn.Embedding(17, 32)
        self.land = nn.Sequential(nn.Linear(24, 48), nn.GELU(), nn.Linear(48, 32), nn.GELU())
        self.meta = nn.Sequential(nn.Linear(3, 16), nn.GELU())
        self.join = nn.Sequential(
            nn.Linear(256 + 32 + 32 + 16, 128), nn.GELU(), nn.Dropout(0.10), nn.Linear(128, 64), nn.GELU()
        )
        self.out = nn.Linear(64 if task != "natural" else 128, 1 if task != "natural" else 17)

    def forward(self, z, i, swap=False):
        x = torch.cat([z[k][i].flatten(1) for k in ("p", "g", "v", "fix")], 1)
        context = self.base(torch.cat([z["b"][i], z["prior"][i], self.image(x)], 1))
        base = torch.cat([context, self.read(z["rec"][i], context)], 1)
        act = self.action(z["which"][i])
        # Allow exact locations and ages on both sides. Only the visual value is switched in the intervention.
        sight = z["off"][i]
        if swap:
            sight = sight.flip(1)
        if not self.use:
            sight = torch.zeros_like(sight)
        meta = self.meta(torch.cat([z["xy"][i] / 4, z["age"][i, :, None].log() / 5], -1))
        h = self.join(torch.cat([base[:, None].expand(-1, 2, -1), act, meta, self.land(sight)], -1))
        return self.out(h.flatten(1)) if self.task == "natural" else self.out(h).squeeze(-1)


def select(z, task):
    return torch.where(z["acted"])[0] if task == "choice" else torch.arange(len(z["natural"]))


def prob(net, z, idx, swap=False):
    with torch.no_grad():
        net.eval()
        return torch.cat([net(z, i, swap) for i in idx.split(256)])


def train(tr, te, task, seed, use, short):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed + 1)
    net = Choice(task, use)
    opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.002)
    valid = torch.zeros(len(tr["natural"]), dtype=torch.bool)
    episodes = tr["query"][:, 0].unique()
    valid[
        torch.isin(
            tr["query"][:, 0],
            episodes[
                torch.randperm(len(episodes), generator=torch.Generator().manual_seed(483))[
                    : max(1, len(episodes) // 6)
                ]
            ],
        )
    ] = True
    idx = select(tr, task)
    va = idx[valid[idx]]
    trainidx = idx[~valid[idx]]
    curve = []
    best = 1.0e8
    for j in range(2 if short else 22):
        net.train()
        for i in trainidx[torch.randperm(len(trainidx), generator=gen)].split(128):
            out = net(tr, i)
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(out, tr[task][i]).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
        score = F.cross_entropy(prob(net, tr, va), tr[task][va]).item()
        curve.append(score)
        if score < best:
            best = score
            weights = copy.deepcopy(net.state_dict())
            epoch = j
        if j - epoch >= 4:
            break
    net.load_state_dict(weights)
    all_ = torch.arange(len(te["natural"]))
    pred = prob(net, te, all_)
    swap = prob(net, te, all_, True)
    if not use:
        torch.testing.assert_close(pred, swap, atol=0, rtol=0)
    return dict(
        out=pred.numpy(), swap=swap.numpy(), n=len(trainidx), val=len(va), best=epoch + 1, curve=curve
    )


def run(smoke):
    guard()
    tr = input_set("train", smoke)
    te = input_set("dev", smoke)
    for task in ("choice", "natural", "passable"):
        for use in (False, True):
            for seed in SEEDS[:1] if smoke else SEEDS:
                name = f"pair_{task}_{int(use)}_{seed}"
                if not smoke and (OUT / (name + ".npz")).exists():
                    continue
                r = train(tr, te, task, seed, use, smoke)
                log(name, r["n"], r["val"], r["best"], round(min(r["curve"]), 4))
                if not smoke:
                    save(name, **r)


def report():
    te = input_set("dev")
    ep = te["query"][:, 0].numpy()
    games = archive("pair_games")
    look = {int(i): k for k, i in enumerate(te["idx"])}
    take = np.array([look[i] for i in games["ids"]])
    np.testing.assert_array_equal(te["query"][take], games["rows"])
    controls = games["rows"][:, 3:5]
    goal = np.array([5, 5, 4, 4])[controls]
    live = (games["stop"].cumsum(-1) - games["stop"]) == 0
    moved = (games["steps"] != 0).any(-1) & live
    reaches = (
        ((moved.cumsum(-1) == goal[:, :, None, None]) & (np.arange(5) + 1 == goal[:, :, None, None]))
        .any(-1)
        .mean(2)
    )
    payoff = (games["reward"] * live * (0.997 ** np.arange(5))).sum(-1).mean(2)

    def engine(v):
        y = v[take]
        if y.shape[-1] == 17:
            y = np.take_along_axis(y, 1 + controls, axis=1)
        j = y.argmax(1)
        return dict(reached=reaches[np.arange(len(j)), j], reward=payoff[np.arange(len(j)), j])

    ref = engine(te["query"][:, 5:7].numpy())
    out = dict(
        controls=dict(
            open=measure(ep[take], ref["reached"], y=reaches.sum(1) - ref["reached"]),
            reward=measure(ep[take], ref["reward"], y=payoff.sum(1) - ref["reward"]),
            different=int((np.ptp(reaches, 1) > 0).sum()),
            immediate_move=float(moved[..., 0].mean()),
        )
    )
    arrays = dict(idx=te["idx"].numpy(), query=te["query"].numpy(), reach=reaches, payoff=payoff, take=take)
    for task in ("choice", "natural", "passable"):
        ids = select(te, task).numpy()
        y = te[task].numpy()
        values = {}
        for method in ["blind", "true", "swap"]:
            logits = np.stack(
                [
                    archive(f"pair_{task}_{int(method != 'blind')}_{seed}")[
                        "swap" if method == "swap" else "out"
                    ]
                    for seed in SEEDS
                ]
            )
            arrays[task + "_" + method] = logits
            q = F.log_softmax(torch.tensor(logits), -1).numpy()
            cost = -q[:, np.arange(len(y)), y]
            accuracy = q.argmax(2) == y[None]
            eng = [engine(z) for z in q]
            values[method] = dict(
                nll=cost[:, ids].mean(0),
                correct=accuracy[:, ids].mean(0),
                seeds=cost[:, ids].mean(1),
                **{k: np.mean([v[k] for v in eng], 0) for k in eng[0]},
            )
        result = {}
        for ref in ("blind", "swap"):
            stats = {}
            for k, v in values["true"].items():
                if k == "seeds":
                    continue
                stats[k] = measure(ep[take if k in ("reached", "reward") else ids], v, y=values[ref][k])
            result[ref] = stats
            log(
                task,
                ref,
                [
                    (k, round(s["mean"], 4), round(s["reference"], 4), np.round(s["ci95"], 4))
                    for k, s in stats.items()
                ],
            )
        result["seeds"] = {k: v["seeds"] for k, v in values.items()}
        out[task] = result
    save("remote", **arrays)
    dump("remote", out)


if __name__ == "__main__":
    if "--report" in sys.argv:
        report()
    else:
        run("--smoke" in sys.argv)
