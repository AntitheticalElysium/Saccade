"""Direct increment and label-free ordinary innovation probes. No agent optimization."""

from decode import ROOT, P, RUN, torch, np, json, estimates
from torch import nn
from torch.nn import functional as F
import time


def get():
    rows = []
    samples = []
    for g in [0, 1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 12]:
        z = dict(np.load(RUN / f"obs{g}.npz"))
        meta = np.load(Path.home() / f".cache/saccade_runs/20261218_request_context/data/meta{g}.npz")
        rows0 = meta["pos"]
        a = z["world"] % 24
        t = z["time"]
        z["motion"] = (rows0[a, t] != rows0[a, t + 1]).any(-1)
        for k in ["response", "initial", "forecast"]:
            z[k] = z[k].reshape(len(a), -1)
        n = len(z["tag"])
        rows.append({k: v[:n] for k, v in z.items() if v.ndim})
        samples.append({k: v[n:] for k, v in z.items() if v.ndim and len(v) > n})
    merge = lambda items: {k: np.concatenate([v[k] for v in items]) for k in items[0]}
    return merge(rows), merge(samples)


from pathlib import Path


def project(x):
    return torch.from_numpy(
        (
            torch.tensor(x)
            @ (
                torch.randn(256, x.shape[1], generator=torch.Generator().manual_seed(1826)).T
                / x.shape[1] ** 0.5
            )
        )
        .bfloat16()
        .float()
        .numpy()
    )


def features(z):
    prior, post, prev, real, guess, origin = [
        z[k].astype("f") for k in ("prior", "post", "orig", "response", "forecast", "initial")
    ]
    delta = real - guess
    pair = np.c_[prev, post]
    return dict(
        prior=prior,
        posterior=post,
        corrected_delta=post - prior,
        step_delta=post - prev,
        prior_post=np.c_[prior, post],
        post_pair=pair,
        raw=project(real - origin).numpy(),
        innovation=project(delta).numpy(),
        sensory_after=project(real).numpy(),
        prediction=project(guess).numpy(),
        joint=np.c_[pair, project(delta).numpy()],
    )


def standard(x, held):
    x = torch.tensor(x, dtype=torch.float)
    d = x[~held]
    return (x - d.mean(0)) / d.std(0).clamp_min(0.00001)


def learn(X, y, train, test, seed):
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(X.shape[1], 128), nn.GELU(), nn.Linear(128, 10))
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    y = torch.tensor(y).long()
    for _ in range(30):
        for ix in torch.randperm(len(train)).split(512):
            i = train[ix]
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(net(X[i]), y[i])
            loss.backward()
            opt.step()
    with torch.no_grad():
        return net(X[test]).argmax(1).numpy()


def amount(z):
    import gc

    y = np.diff(z["truth"], axis=1)[:, 0]
    kind = z["tag"]
    test = z["world"] >= 216
    c = np.load(P / "20261219_belief_audit/counters.npz")
    ix = np.argsort(z["world"][test], kind="stable")
    assert np.array_equal(z["src"][test][ix] if "src" in z else z["time"][test][ix], c["source"])
    rep = features(z)
    rep["type"] = np.ones((len(kind), 1), "f")
    rep["permuted"] = rep["post_pair"].copy()
    preds = {}
    data = {}
    for name, x in rep.items():
        guess = np.zeros((len(y), 2), int)
        for tag in ["drink", "cow", "plant"]:
            mask = kind == tag
            tr = np.where(mask & ~test)[0]
            ev = np.where(mask & test)[0]
            if name == "permuted":
                x[tr] = x[np.random.default_rng(1723).permutation(tr)]
            X = standard(x, test | ~mask)
            for j in range(2):
                guess[ev, j] = learn(X, y, tr, ev, 1812 + j)
        preds[name] = guess[test][ix]
        data[name] = (guess[test] == y[test, None]).mean(1)[ix]
        print(name, data[name].mean(), flush=True)
        gc.collect()
    tag = kind[test][ix]
    truth = y[test][ix]
    data["incremental"] = data["joint"] - data["post_pair"]
    data["posterior_uplift"] = data["posterior"] - data["prior"]
    out = {}
    for k, mask in [
        ("all", test[test]),
        ("conflict", c["after"] != c["native"]),
        ("drink", tag == "drink"),
        ("cow", tag == "cow"),
        ("plant", tag == "plant"),
    ]:
        out[k] = estimates(c["world"][mask], {f: v[mask] for f, v in data.items()})
        classes = np.char.add(tag, truth.astype(str))
        out[k]["macro"] = {
            f: float(np.mean([v[mask & (classes == a)].mean() for a in np.unique(classes[mask])]))
            for f, v in data.items()
        }
    np.savez_compressed(ROOT / "direct.npz", y=truth, world=c["world"], tag=tag, **preds)
    (ROOT / "direct.json").write_text(json.dumps(out, indent=1) + "\n")


def residual(z):
    test = z["world"] >= 216
    delta = torch.tensor(z["response"].astype("f") - z["forecast"].astype("f"))
    size = delta.square().mean(1, keepdim=True).sqrt()
    y = torch.cat([delta, size], 1)
    mu = y[~test].mean(0)
    out = {}
    data = {}
    for k, a in features(z).items():
        x = standard(a, test)
        for ratio in (0.01, 0.1):
            gram = x[~test].T @ x[~test]
            gram.diagonal().add_(len(x[~test]) * ratio)
            w = torch.linalg.solve(gram, x[~test].T @ (y[~test] - mu))
            err = (x[test] @ w + mu - y[test]).square()
            for name, r in [("signed", slice(0, -1)), ("size", slice(-1, None))]:
                loss = err[:, r].mean(1).numpy()
                base = (y[test] - mu)[:, r].square().mean(1).numpy()
                data[k + "_" + name + ("_high" if ratio == 0.1 else "")] = loss
                data["mean_" + name] = base
    for tag, m in [("all", test[test]), ("moved", z["motion"][test]), ("same", ~z["motion"][test])]:
        d = {}
        for name, r in data.items():
            b = data["mean_" + ("signed" if "signed" in name else "size")]
            d[name] = (b[m] - r[m]) / b[m].mean()
        out[tag] = estimates(z["world"][test][m], d)
    np.savez_compressed(ROOT / "ordinary.npz", world=z["world"][test], motion=z["motion"][test], **data)
    (ROOT / "ordinary.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    torch.set_num_threads(2)
    a, b = get()
    residual(b)
    amount(a)
