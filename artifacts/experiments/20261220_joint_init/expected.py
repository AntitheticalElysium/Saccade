"""Input and output tokens use different coordinates. Learn the expected posterior before comparing it with the observation."""

from extra import ROOT, torch, np, json, get, standard, learn, estimates


def main():
    torch.set_num_threads(2)
    z, o = get()
    train = o["world"] < 216
    ev = ~train
    hold = z["world"] >= 216
    y = np.diff(z["truth"], axis=1)[:, 0]
    out = {}
    pred = {}
    for x, yfield in (("prior", "post"), ("orig", "post")):
        tx = torch.tensor(o[x][train]).float()
        ty = torch.tensor(o[yfield][train]).float()
        mx = tx.mean(0)
        my = ty.mean(0)
        X = tx - mx
        gram = X.T @ X
        gram.diagonal().add_(len(tx) * 0.01)
        w = torch.linalg.solve(gram, X.T @ (ty - my))

        def residual(d):
            return torch.tensor(d[yfield]).float() - my - (torch.tensor(d[x]).float() - mx) @ w

        base = (torch.tensor(o[yfield][ev]).float() - my).square().mean()
        err = residual(o)[ev].square().mean()
        out[x + "_R2"] = float(1 - err / base)
        feat = residual(z).numpy()
        guess = np.zeros((len(y), 2), int)
        for name in ["drink", "cow", "plant"]:
            mask = z["tag"] == name
            tr, te = np.flatnonzero(mask & ~hold), np.flatnonzero(mask & hold)
            u = standard(feat, hold | ~mask)
            for i in range(2):
                guess[te, i] = learn(u, y, tr, te, 1812 + i)
        pred[x] = guess[hold]
    out["amount"] = estimates(z["world"][hold], {k: (v == y[hold, None]).mean(1) for k, v in pred.items()})
    print(out, flush=True)
    (ROOT / "expected.json").write_text(json.dumps(out, indent=1) + "\n")
    np.savez_compressed(ROOT / "expected.npz", y=y[hold], world=z["world"][hold], **pred)


if __name__ == "__main__":
    main()
