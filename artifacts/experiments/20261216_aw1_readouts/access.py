"""Test read-only imagined poses with the actual AP1 store weights. Readout learns only from sensed TRAIN displacements."""

from .common import C, torch, np, dump, save, log, guard, OUT, archive, measure
from .dataset import read
from .fit import rebuild, SEEDS
from .models import Query
from .localize import weights
from .query_bank import locomotion
from .evaluate import collect
from torch import nn
import torch.nn.functional as F
from copy import deepcopy
import sys


@torch.no_grad()
def address(template, d, commands):
    """A soft address per command, from the trained motion query. Select by I(command; position) on TRAIN."""
    ids = torch.randperm(len(d["b"]), generator=torch.Generator().manual_seed(81))[:1536]
    w = []
    for a in commands.tolist():
        w.append(
            torch.cat(
                [weights(template, d["world"][i].float(), torch.full_like(i, a)) for i in ids.split(128)]
            ).mean(0)
        )
    p = torch.stack(w)[:, :, :81]
    # Give no credit for attention mass outside the stored spatial channels.
    info = (p * ((p + 1e-10).log() - (p.mean(0) + 1e-10).log())).sum(-1).mean(0)
    att = torch.zeros((17, 81))
    att[commands] = p[:, info.argmax()]
    return att, info


class Access(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.free = kind == "query"
        self.emb = nn.Embedding(17, 64)
        if self.free:
            self.read = Query(128, 64, n=81)
        self.score = nn.Sequential(
            nn.Linear((16 if kind == "sensor" else 128) + (64 if self.free else 0), 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

    def forward(self, x, a):
        if self.free:
            q = self.emb(a)
            x = torch.cat([q, self.read(x, q)], 1)
        return self.score(x).flatten()


def source(d, commands):
    j = torch.where(torch.isin(d["target"], commands))[0]
    y = d["movement"][j].any(1).float()
    x = torch.cat([d["read"][j], d["direct"][j]], -1)
    return d["target"][j], y, x, d["p"][j]


def prep(x, a, kind, att):
    if kind == "query":
        return x
    return torch.cat(
        [torch.bmm(att[cmd, None], xi.float()).squeeze(1) for cmd, xi in zip(a.split(256), x.split(256))]
    )


def fit(examples, kind, seed, att):
    torch.manual_seed(seed + 2222)
    net = Access(kind)
    opt = torch.optim.AdamW(net.parameters(), lr=0.001)
    data = [(a, y, prep(p if kind == "sensor" else v, a, kind, att)) for a, y, v, p in examples]
    a, y, x = data[0]
    av, yv, xv = data[1]
    best, at = 1e9, -1
    hist = []
    for epoch in range(24):
        net.train()
        for i in torch.randperm(len(a)).split(256):
            opt.zero_grad(set_to_none=True)
            s = net(x[i].float(), a[i])
            loss = F.binary_cross_entropy_with_logits(s, y[i])
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1)
            opt.step()
        net.eval()
        with torch.no_grad():
            pred = torch.cat([net(xv[i].float(), av[i]) for i in torch.arange(len(av)).split(256)])
            score = F.binary_cross_entropy_with_logits(pred, yv).item()
            hist.append([score, float(((pred > 0) == yv).float().mean())])
            if score < best:
                at = epoch
                best = score
                state = deepcopy(net.state_dict())
            if epoch - at >= 4:
                break
    log(seed, kind, at + 1, hist[at])
    return dict(params=state, epoch=at + 1, curve=hist)


def train():
    guard()
    empirical = locomotion()
    commands = torch.where(empirical.any(1))[0]
    tr = read("train")
    examples = [source(d, commands) for d in [tr, read("val")]]
    for seed in SEEDS[:2]:
        path = OUT / f"transfer{seed}.pt"
        if path.is_file():
            continue
        att, mi = address(rebuild("motion", "world", seed), tr, commands)
        log(mi, att[commands].max(1))
        trained = {k: fit(examples, k, seed, att) for k in ("sensor", "att", "query")}
        torch.save(dict(weights=trained, att=att, mi=mi, emp=empirical), path)


@torch.no_grad()
def evaluate(prefix="transfer", tag="prospective"):
    panel = collect("prospect", 64)
    order = np.argsort(panel["idx"])
    np.testing.assert_array_equal(panel["idx"][order], np.arange(len(order)))
    d = {k: torch.as_tensor(x[order]) for k, x in panel.items()}
    g = archive("pair_games")
    z = archive("remote")
    np.testing.assert_array_equal(g["rows"][:, 0], d["game"])
    np.testing.assert_array_equal(g["rows"][:, 1], d["ts"].flatten())
    assert np.array_equal(d["action"].numpy() - 1, g["rows"][:, 3:5])
    ep = d["game"].numpy()
    assert len(set(ep)) == 256
    a = d["action"].flatten()
    acts = d["action"]
    hist = {}
    score = {}
    # Oracle sighting and direct controls. Rebuild original p values without giving any labels to the net.
    off = C.combine([dict(np.load(p)) for p in sorted(OUT.glob("past_dev_????.npz"))])
    pick = {x: i for i, x in enumerate(off["idx"])}
    sensory = torch.as_tensor(off["off"][[pick[j] for j in g["ids"]], :, :16]).float()
    stats = {}
    for seed in SEEDS[:2]:
        t = torch.load(OUT / f"{prefix}{seed}.pt", map_location="cpu", weights_only=True)
        att = t["att"]
        stats[seed] = dict(
            info=t["mi"].tolist(),
            index=att[acts.unique()].argmax(1).tolist(),
            peak=att[acts.unique()].amax(1).tolist(),
            profiles={},
        )
        for kind, res in t["weights"].items():
            net = Access(kind)
            net.load_state_dict(res["params"])
            net.eval()
            stats[seed]["profiles"][kind] = res["curve"][res["epoch"] - 1]

            def add(tag, x):
                q = net(x.float(), a).reshape(-1, 2)
                score.setdefault(tag, []).append(q.numpy())

            if kind == "sensor":
                add(kind, sensory.flatten(0, 1))
                continue
            act = d["action"]
            supply = d["prospective"]
            x = prep(supply.flatten(0, 1), a, kind, att)
            add(kind, x)
            add(
                kind + "_today", prep(d["current"][:, None].expand(-1, 2, -1, -1).flatten(0, 1), a, kind, att)
            )
            add(kind + "_other", prep(supply.roll(1, 0).flatten(0, 1), a, kind, att))
            # Switch only the destination memory value between options, keeping all other slots and commands in place.
            switched = supply.clone()
            i = torch.arange(len(acts))[:, None]
            j = torch.arange(2)[None]
            k = att[act].argmax(2)
            switched[i, j, k] = supply[i, 1 - j, k.flip(1)]
            add(kind + "_exchanged", prep(switched.flatten(0, 1), a, kind, att))
    metrics = {}
    target = g["rows"][:, 5:7].argmax(1)
    arrays = {k: np.stack(v) for k, v in score.items()}
    for name, val in arrays.items():
        i = val.argmax(-1)
        metrics[name] = dict(
            correct=(i == target).mean(0),
            reached=z["reach"][np.arange(len(i[0])), i].mean(0),
            expected=z["payoff"][np.arange(len(i[0])), i].mean(0),
            calibration=((torch.tensor(val).sigmoid().numpy() - z["reach"]) ** 2).mean((0, 2)),
        )
    np.testing.assert_array_equal(z["query"][z["take"]], g["rows"])
    ref = z["passable_blind"][:, z["take"]].argmax(-1)
    metrics["matching_control"] = dict(
        reached=z["reach"][np.arange(len(target)), ref].mean(0),
        expected=z["payoff"][np.arange(len(target)), ref].mean(0),
        correct=(ref == target).mean(0),
    )
    for name, row in metrics.items():
        base = (
            name.split("_")[0] + "_today"
            if name not in ("sensor", "matching_control")
            else "matching_control"
        )
        hist[name] = {
            k: measure(ep, x, y=metrics[base][k] if k in metrics[base] else None) for k, x in row.items()
        }
        hist[name]["vs_blind"] = measure(ep, row["reached"], y=metrics["matching_control"]["reached"])
        log(name, [round(row[k].mean(), 4) for k in ("correct", "reached", "expected")])
    save(tag, ep=ep, target=target, **arrays)
    dump(tag, dict(fits=stats, comparison=hist))


if __name__ == "__main__":
    if "--report" in sys.argv:
        evaluate()
    else:
        train()
