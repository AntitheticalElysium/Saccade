"""Sensitivity to a nonlinear readout of prediction error. Hyperparameters selected on TRAIN worlds only."""

from extra import ROOT, get, torch, np, json, features, nn


def one(x, y, tr, valid, test, seed):
    torch.manual_seed(seed)
    x = torch.tensor(x, dtype=torch.float)
    x = (x - x[tr].mean(0)) / x[tr].std(0).clamp_min(1e-5)
    out = []
    cuts = (-1, 1)
    for part in (y[:, :-1], y[:, -1:]):
        mu = part[tr].mean(0)
        scale = (part[tr] - mu).square().mean().sqrt()
        target = (part - mu) / scale
        net = nn.Sequential(nn.Linear(x.shape[1], 192), nn.GELU(), nn.Linear(192, target.shape[1]))
        opt = torch.optim.AdamW(net.parameters(), lr=0.0015)
        hold = []
        best = float("inf")
        for ep in range(20):
            for ix in torch.randperm(len(tr)).split(384):
                i = tr[ix]
                opt.zero_grad(set_to_none=True)
                loss = (net(x[i]) - target[i]).square().mean()
                loss.backward()
                opt.step()
            with torch.no_grad():
                error = float((net(x[valid]) - target[valid]).square().mean())
                if error < best:
                    best = error
                    chosen = ep + 1
                    pred = net(x[test]) * scale + mu
        loss = (pred - part[test]).square().mean(1).numpy()
        baseline = (part[test] - mu).square().mean(1).numpy()
        out.append((loss, baseline, chosen))
    return out


def main():
    torch.set_num_threads(2)
    z = get()[1]
    w = z["world"]
    held = w >= 216
    val = (w >= 192) & (w < 216)
    tr = np.where(~held & ~val)[0]
    ev = np.where(held)[0]
    delta = torch.tensor(z["response"].astype("f") - z["forecast"].astype("f"))
    y = torch.cat([delta, delta.square().mean(1, keepdim=True).sqrt()], 1)
    print(len(tr), val.sum(), len(ev))
    data = {}
    out = {}
    boot = np.random.default_rng(6445).multinomial(96, np.full(96, 1 / 96), 5000)
    for k, a in features(z).items():
        if k not in {
            "prior",
            "posterior",
            "corrected_delta",
            "prior_post",
            "post_pair",
            "raw",
            "innovation",
            "sensory_after",
            "prediction",
        }:
            continue
        result = [one(a, y, tr, np.where(val)[0], ev, s) for s in [197, 217]]
        out[k] = {}
        for j, name in enumerate(["signed", "size"]):
            err = np.mean([row[j][0] for row in result], axis=0)
            base = result[0][j][1]
            data[k + "_" + name] = err
            data["base_" + name] = base
            hist = lambda v: np.bincount(w[ev] - 216, weights=v, minlength=96)
            values = 1 - (boot @ hist(err)) / (boot @ hist(base))
            out[k][name] = [
                float(1 - err.sum() / base.sum()),
                *np.quantile(values, [0.025, 0.975]).tolist(),
                [row[j][2] for row in result],
            ]
        print(k, out[k], flush=True)
    np.savez_compressed(ROOT / "nonlinear.npz", world=w[ev], **data)
    (ROOT / "nonlinear.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
