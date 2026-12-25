"""One address at a time. Which encounters matter for predicting the next sensation?"""

from .reliability import sample, tensors
from .core import torch, np, SEEDS, RUN, write, load, save, log, se, guard
from copy import deepcopy
from torch import nn


class Update(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.write = nn.Sequential(nn.Linear(25, 32), nn.SiLU(), nn.Linear(32, 1))
        nn.init.zeros_(self.write[-1].weight)
        nn.init.zeros_(self.write[-1].bias)
        self.decode = nn.Sequential(nn.Linear(32, 48), nn.SiLU(), nn.Linear(48, 16))

    def forward(self, d, i, check=False, decode=True):
        x = d["evidence"][i].float()
        u = d["valid"][i]
        y = x.clone()
        if self.mode != "gaze":
            y[:, :, 24] = 0
        if self.mode == "constant":
            y.zero_()
        a = self.write(y).squeeze(-1).sigmoid() * u
        a = torch.where(u & (u.int().cumsum(1) == 1), 1.0, a)
        tail = torch.cumprod((1 - a).flip(1), 1).flip(1)
        w = a * torch.cat([tail[:, 1:], torch.ones_like(tail[:, :1])], 1)
        m = (w[:, :, None] * x).sum(1)
        if check:
            r = torch.zeros_like(m)
            for k in range(x.size(1)):
                r = r + a[:, k, None] * (x[:, k] - r)
            torch.testing.assert_close(m, r, rtol=1e-5, atol=1e-6)
            torch.testing.assert_close(w.sum(1), torch.ones_like(w[:, 0]))
        base = m[:, :16]
        if self.mode == "conditional" and decode:
            base = base + self.decode(torch.cat((m[:, :24], d["lamp"][i].float()), 1))
        return base, m[:, :24], a[:, -1], w


def fit(model, s, tr, va):
    opt = torch.optim.AdamW(model.parameters(), lr=0.006, weight_decay=0.002)
    h = []
    best = np.inf
    g = torch.Generator().manual_seed(s)
    for k in range(18):
        for i in torch.randperm(len(tr["truth"]), generator=g).split(512):
            opt.zero_grad(set_to_none=True)
            pred = model(tr, i)[0]
            loss = (pred - tr["truth"][i].float()).square().mean()
            loss.backward()
            opt.step()
        with torch.no_grad():
            pred = torch.cat([model(va, i)[0] for i in torch.arange(len(va["truth"])).split(512)])
            err = float((pred - va["truth"].float()).square().mean())
            h.append(err)
            if err < best:
                best = err
                at = k
                states = deepcopy(model.state_dict())
            if k - at >= 4:
                break
    log(model.mode, s, at, best)
    return dict(state=states, loss=h, best=at)


def main():
    guard()
    tr = sample("train")
    sub = np.random.default_rng(81915).choice(len(tr["ep"]), 80000, replace=False)

    def prep(z):
        return {**tensors(z), "lamp": torch.tensor(z["lamp"])}

    train = prep({k: v[sub] for k, v in tr.items()})
    del tr
    val = prep(sample("valid"))
    test = prep(sample("dev"))
    probe = nn.Sequential(nn.Linear(24, 96), nn.SiLU(), nn.Linear(96, 17))
    probe.load_state_dict(torch.load(RUN / "rel_probe.pt", weights_only=True))
    bench = load("witness")
    e = bench["ep"]
    labels = np.concatenate([np.load(p)["value"] for p in sorted(RUN.glob("rel_dev_????.npz"))])
    masks = ["any", "clear", "occlusion", "witnessed", "unknown", "stable", "shared", "long"]
    out = {}
    stats = {}
    for mode in ["constant", "content", "gaze", "conditional"]:
        preds = []
        alphas = []
        for s in SEEDS:
            path = RUN / f"update_{mode}_{s}.pt"
            torch.manual_seed(s)
            model = Update(mode)
            if not path.exists():
                torch.save(fit(model, s, train, val), path)
            model.load_state_dict(torch.load(path, weights_only=True)["state"])
            with torch.no_grad():
                values = [
                    model(test, i, j == 0, False) for j, i in enumerate(torch.arange(len(e)).split(512))
                ]
                preds.append(torch.cat([z[1] for z in values]))
                alphas.append(torch.cat([z[2] for z in values]))
        pred = torch.stack(preds).mean(0)
        y = (probe(pred).detach().argmax(1).numpy() == labels).astype(float)
        loss = (pred[:, :16] - test["truth"].float()).square().mean(1).numpy()
        wt = torch.stack(alphas).mean(0).numpy()
        out[mode + "_correct"] = y
        out[mode + "_mse"] = loss
        out[mode + "_alpha"] = wt
        stats[mode] = {}
        for m in masks:
            sel = bench[m]
            refs = {k: se(e, y, sel, bench[k + "_correct"]) for k in ["age", "latest", "content", "all"]}
            refs.update(last=se(e, wt, sel), loss=se(e, loss, sel, bench["age_mse"]))
            stats[mode][m] = refs
        log(
            mode,
            [(k, round(a["latest"]["mean"], 4), round(a["last"]["mean"], 4)) for k, a in stats[mode].items()],
        )
        save("updated", ep=e, **out)
        write("updated", stats)


if __name__ == "__main__":
    main()
