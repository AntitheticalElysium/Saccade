"""Accessible source amount, scored after privileging the event, upstream and downstream of the projection."""

import json
import torch
from torch import nn
from torch.nn import functional as F
from archive import ROOT, SRC, HISTORY, DATA, save, Boot
from counts import label
import numpy as np
import sys


def assemble(g, state, held):
    z = dict(np.load(DATA / f"meta{g}.npz"))
    lab = label(g)
    if held:
        packet = json.loads((HISTORY / "laws.json").read_text())["batches"][str(g)]["strict"]
        entries = [(r["world"] % 24, r["source"], r["tag"]) for r in packet]
    else:
        entries = [
            (j, t, k) for k in ["drink", "cow", "plant"] for j, t in zip(*np.where(lab[k] & ~lab["dead"]))
        ]
    lane, t, kind = map(np.array, zip(*entries))
    col = kind == "drink"
    s = lab["time"][lane, t]
    assert (z["act"][lane, s] == 5).all()
    digit = np.where(col, lab["raw"][lane, t], lab["food"][lane, t])
    rise = np.where(col, lab["d"][lane, t], lab["f"][lane, t])

    def get(key):
        x = np.load(DATA / f"{g}_{key}.npy", mmap_mode="r")
        return torch.tensor(x[lane[:, None], s[:, None] + np.arange(2)])

    f = get("fix").long()
    p = get("p").float()
    g0 = get("g").float()
    win = (f[:, :, 0] - 1) * 7 + f[:, :, 1] - 1
    v = get("v").float()
    a = F.one_hot(torch.tensor(z["act"][lane, s]).long(), 17)
    r = torch.tensor(z["reward"][lane, s + 1])
    done = torch.tensor(z["done"][lane, s + 1])
    assert not done.any()
    obs = torch.cat([p.flatten(2), g0.flatten(2), F.one_hot(win, 49).float(), v], -1)
    full = (
        torch.cat([obs.flatten(1), a, r.sign()[:, None] * torch.log1p(r.abs())[:, None], done[:, None]], -1)
        .bfloat16()
        .float()
    )

    def convert(data, kind):
        return (
            F.linear(
                data,
                state["read." + kind + ".weight"].bfloat16().float(),
                state["read." + kind + ".bias"].bfloat16().float(),
            )
            .bfloat16()
            .float()
        )

    u = convert(full, "v")
    o = convert(u, "out")
    selected = p[torch.arange(len(p)), :, torch.tensor(col.astype(int)) + 64]
    return dict(
        w=lane + 24 * g,
        src=s,
        tag=kind,
        truth=np.stack([digit, digit + rise], 1),
        slot=selected.flatten(1).numpy(),
        coarse=p.flatten(1).numpy(),
        value=u.numpy(),
        output=o.numpy(),
        recent=u[:, -64:].numpy(),
    )


def classify(train, quiz, y):
    c = train.mean(0)
    d = train.std(0).clip(min=1.0e-5)
    x = torch.tensor((train - c) / d, dtype=torch.float32)
    q = torch.tensor((quiz - c) / d, dtype=torch.float32)
    y = torch.tensor(y, dtype=torch.long)
    truth = F.one_hot(y, 10).flatten(1).double()
    prior = truth.mean(0)
    gram = x.double().T @ x.double()
    gram.diagonal().add_(len(x) * 1.0e-4)
    coef = torch.linalg.solve(gram, x.double().T @ (truth - prior))
    models = [(q.double() @ coef + prior).reshape(-1, 2, 10).argmax(-1).numpy()]
    for seed in [1812, 1813]:
        torch.manual_seed(seed)
        net = nn.Sequential(nn.Linear(x.shape[1], 128), nn.GELU(), nn.Linear(128, 20))
        opt = torch.optim.AdamW(net.parameters(), lr=0.002)
        for it in range(30):
            for rows in torch.randperm(len(x)).split(512):
                loss = F.cross_entropy(net(x[rows]).view(-1, 10), y[rows].flatten())
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        with torch.no_grad():
            models.append(net(q).reshape(-1, 2, 10).argmax(-1).numpy())
    return np.stack(models, 1)


def probe():
    state = torch.load(SRC / "run" / "final_1800.pt", map_location="cpu", mmap=True, weights_only=False)[
        "belief"
    ]

    def data(indices, held):
        packs = [assemble(g, state, held) for g in indices]
        return {k: np.concatenate([d[k] for d in packs]) for k in packs[0]}

    fit = data([0, 1, 2, 3, 5, 6, 7, 8], False)
    test = data([9, 10, 11, 12], True)
    assert len(test["w"]) == 752
    pred = {k: test[k] for k in ["truth", "tag", "w", "src"]}
    pred["fit_counts"] = np.array([len(fit["w"]), sum(fit["tag"] == "drink")])
    for name in ["slot", "coarse", "value", "output", "recent"]:
        guesses = np.empty((752, 3, 2), int)
        for water in [True, False]:
            i = (fit["tag"] == "drink") == water
            j = (test["tag"] == "drink") == water
            guesses[j] = classify(fit[name][i], test[name][j], fit["truth"][i])
        pred[name] = guesses
        print(name, flush=True)
    np.savez_compressed(ROOT / "payload.npz", **pred)
    return pred


def summary(d):
    _, ix = np.unique(np.c_[d["w"], d["src"]], axis=0, return_index=True)
    v = dict(fitting=d["fit_counts"], n=len(ix))
    for name in ["slot", "coarse", "value", "output", "recent"]:
        before = d[name][:, :, 0]
        after = d[name][:, :, 1]
        hit = after - before == (d["truth"][:, 1] - d["truth"][:, 0])[:, None]
        v[name] = dict(
            rates=hit.mean(0),
            unique=hit[ix].mean(0),
            exact=(d[name] == d["truth"][:, None]).all(-1).mean(0),
            mlp=Boot(d["w"]).estimate(hit[:, 1:].mean(1)),
        )
    save("payload", v)
    print("calibration", v["fitting"], "unique", len(ix))
    for k, val in v.items():
        if isinstance(val, dict):
            print(k, val["rates"], val["mlp"]["ci"])


if __name__ == "__main__":
    torch.set_num_threads(3)
    summary(dict(np.load(ROOT / "payload.npz")) if "--report" in sys.argv else probe())
