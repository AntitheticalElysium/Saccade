"""Is the strength of a content match informative beyond relative ranking?"""

from .associate import examples, Bind, dataset
from .core import np, torch, log, save, write, load, SEEDS, se, RUN, exists
from .refuse import auc
from torch.nn import functional as F
from copy import deepcopy


def positive(role):
    x = examples(role)
    d = dataset.dataset(role, "actor")
    return torch.tensor(x["cue"]).float(), d["store"][x["row"], x["key"]].float()


def loss(net, q, y, mode, train):
    a, b = net.q(q), net.k(y)
    if mode == "predict":
        return F.mse_loss(b[:, :16], q)
    if mode == "nce":

        def score(v):
            return (F.normalize(a, dim=-1) * F.normalize(v, dim=-1)).sum(1) * net.beta.exp().clamp(max=100)

        return (F.softplus(-score(b)) + F.softplus(score(b.roll(1, 0)))).mean()

    def penalty(v):
        z = v - v.mean(0)
        cov = z.T @ z / (len(z) - 1)
        d = cov.diag()
        return 25 * (1 - (d + 0.0001).sqrt()).relu().mean() + (cov.square().sum() - d.square().sum()) / len(d)

    return 25 * F.mse_loss(a, b) + penalty(a) + penalty(b)


def path(mode, s):
    return RUN / f"pair_{mode}_{s}.pt"


def train(tr, va, mode, s):
    torch.manual_seed(s)
    net = Bind("store")
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    top = float("inf")
    for epoch in range(20):
        net.train()
        for g in torch.randperm(len(tr[0])).split(512):
            opt.zero_grad(set_to_none=True)
            f = loss(net, *(w[g] for w in tr), mode, True)
            f.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            cost = float(loss(net, *va, mode, False))
        if cost < top:
            best = deepcopy(net.state_dict())
            top = cost
            at = epoch
        if epoch - at >= 4:
            break
    torch.save(best, path(mode, s))
    log(mode, s, at, top)


@torch.no_grad()
def apply(mode, role):
    from .search import supports

    d, ix, e, t, g, eligible, vis = supports(role)
    info = load("available_" + role)
    codes = info["kind"]
    rows = info["idx"]
    query = torch.from_numpy(
        load("cues")["values"][
            codes, np.random.default_rng(629174 + int(role == "dev")).integers(64, size=len(rows))
        ]
    ).float()
    inv = np.full(len(d["ep"]), -1)
    inv[ix] = np.arange(len(ix))
    assert inv[rows].min() >= 0
    check = g[inv[rows]] == codes[:, None]
    np.testing.assert_array_equal(check.any(1), info["present"])
    pred = []
    for s in SEEDS:
        net = Bind("store")
        net.load_state_dict(torch.load(path(mode, s), weights_only=True, map_location="cpu"))
        a = query if mode == "predict" else net.q(query)
        # Embed just once per physical address, repeated across queries.
        b = torch.cat([net.k(t.float()) for t in d["store"][ix].split(128)])
        if mode == "predict":
            b = b[:, :, :16]
        score = F.normalize(a, dim=-1)
        keys = F.normalize(b, dim=-1)
        q = torch.from_numpy(inv[rows])
        z = torch.cat([(score[i, None] * keys[q[i]]).sum(2) for i in torch.arange(len(q)).split(256)])
        pred.append(z.numpy())
    x = np.stack(pred).mean(0)
    x[~eligible[inv[rows]]] = -np.inf
    picked = x.argmax(1)
    v = x.max(1)
    hit = check[np.arange(len(rows)), picked]
    save("familiar_" + mode + "_" + role, max=v, hit=hit, pick=picked)
    return v, hit


def main():
    tr = positive("train")
    va = positive("valid")
    results = {}
    for mode in ["vicreg", "nce", "predict"]:
        for s in SEEDS:
            if not path(mode, s).exists():
                train(tr, va, mode, s)
        u = load("available_valid")
        d = load("available_dev")

        def outcome(role):
            key = "familiar_" + mode + "_" + role
            if exists(key):
                a = load(key)
                return a["max"], a["hit"]
            return apply(mode, role)

        v, _ = outcome("valid")
        x, hit = outcome("dev")
        m = d["present"]
        ep = d["ep"]
        rate = {}
        for target in (0.5, 0.75, 0.9, 0.95):
            th = np.quantile(v[u["present"]], 1 - target)
            prev = np.quantile(u["store"][u["present"]], 1 - target)
            ok = x >= th
            ref = d["store"] >= prev
            rate[str(target)] = dict(
                threshold=float(th),
                tpr=se(ep, ok, m, ref),
                fpr=se(ep, ok, ~m, ref),
                precision=se(ep, hit, ok),
                correct=se(ep, hit, m, d["store_ok"]),
                hit=se(ep, ok & hit, m, ref & d["store_ok"]),
            )
        results[mode] = dict(auc=auc(m, x), targets=rate)
        log(mode, results[mode]["auc"], rate["0.9"]["fpr"], rate["0.9"]["correct"])
    write("familiarity", results)


if __name__ == "__main__":
    main()
