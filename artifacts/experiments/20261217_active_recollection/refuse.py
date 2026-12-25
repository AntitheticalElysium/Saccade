"""Retrospective availability and abstention with and without a valid item in the archive."""

from .core import np, torch, log, write, save, se, load, SEEDS
from .associate import get
from .search import supports
from torch.nn import functional as F
from scipy.stats import rankdata
from craftax.craftax_classic.constants import BlockType


@torch.no_grad()
def queries(role):
    d, idx, e, t, target, known, screen = supports(role)
    q = load("cues")
    which, kind = [], []
    for k in np.flatnonzero(q["count"]):
        if k <= 1:
            continue
        js = np.flatnonzero((known.sum(1) >= 4) & ~(screen == k).any(1))
        which.extend(js)
        kind.extend([k] * len(js))
    a = np.array(which)
    code = np.array(kind)
    seed = 629174 + int(role == "dev")
    exemplars = torch.tensor(q["values"][code, np.random.default_rng(seed).integers(64, size=len(a))]).float()
    loc = target[a] == code[:, None]
    valid = known[a]
    count = loc.sum(1)
    seen = d["count"][idx[a]].numpy()
    clocks = d["old_time"][idx[a]].numpy()
    lag = t[a] - clocks[np.arange(len(a)), loc.argmax(1)]
    out = dict(
        ep=e[a],
        kind=code,
        idx=idx[a],
        present=count > 0,
        one=(count == 1) & (np.sum(loc * seen, 1) == 1),
        one_location=count == 1,
        age=lag,
        load=valid.sum(1),
        chance=count / valid.sum(1),
    )
    for name in ("store", "old", "cosine"):
        heads = [get(name, s) for s in SEEDS] if name != "cosine" else []
        data = []
        for j in torch.arange(len(a)).split(512):
            x = d["old" if name == "cosine" else name][idx[a[j.numpy()]]].float()
            if heads:
                z = torch.stack([f(exemplars[j], x) for f in heads]).mean(0)
            else:
                z = F.cosine_similarity(exemplars[j, None], x, dim=-1)
            data.append(z.masked_fill(~torch.as_tensor(valid[j.numpy()]), -torch.inf).numpy())
        score = np.concatenate(data)
        out[name] = score.max(1)
        out[name + "_ok"] = loc[np.arange(len(a)), score.argmax(1)]
    save("available_" + role, **out)
    return out


def auc(y, v):
    n = y.sum()
    if n in (0, len(y)):
        return None
    return float((rankdata(v)[y].sum() - n * (n + 1) / 2) / (n * (len(y) - n)))


def report():
    a = queries("valid")
    d = queries("dev")
    result = {}
    for k in ("store", "old", "cosine"):
        threshold = np.quantile(a[k][a["present"]], 0.1)
        yes = d[k] >= threshold
        real = d["present"]
        ep = d["ep"]
        ok = d[k + "_ok"]
        table = dict(
            threshold=threshold,
            auc=auc(real, d[k]),
            tpr=se(ep, yes, real),
            false=se(ep, yes, ~real),
            correct=se(ep, ok, real, d["chance"]),
            one=se(ep, ok, d["one"], d["chance"]),
            single_location=se(ep, ok, d["one_location"], d["chance"]),
            old_one=se(ep, ok, d["one_location"] & (d["age"] > 64), d["chance"]),
            selective=se(ep, ok, yes),
            per_item={},
        )
        for u in np.unique(d["kind"]):
            keep = d["kind"] == u
            table["per_item"][BlockType(int(u)).name] = dict(
                auc=auc(real[keep], d[k][keep]),
                tpr=se(ep, yes, real & keep),
                false=se(ep, yes, ~real & keep),
                correct=se(ep, ok, real & keep, d["chance"]),
            )
        log(k, table["auc"], table["tpr"], table["false"], table["one"])
        result[k] = table
    write("availability", result)


if __name__ == "__main__":
    report()
