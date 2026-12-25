"""After inspecting the endpoint tests, vary the choice weights only within each already trained head."""

from compare import ROOT, SEEDS, odds, np, metrics, grouped, write


def main():
    out = {}
    for name in ["current", "history", "full"]:
        z = np.stack([np.load(ROOT / f"run/{name}{seed}.npz")[name] for seed in SEEDS]).astype(float)
        original = odds(z.sum(3))
        terms = [0.0, 0.25, 0.375, 0.625, 0.75, 1.0]
        policies = np.array([odds(2 * (w * z[:, :, :, 0] + (1 - w) * z[:, :, :, 1])) for w in terms])
        delta = policies - original[None]
        out[name] = {}
        for k in [
            "visual",
            "visual_a",
            "visual_b",
            "changed",
            "death",
            "reward",
            "continued",
            "pay",
            "zombie",
            "expert",
            "judge",
        ]:
            a, mask = metrics[k]
            r = np.einsum("isnw,nw->ins", delta, a)
            out[name][k] = {
                str(w): dict(delta=d.tolist(), fits=f[mask].mean(0).tolist())
                for w, d, f in zip(terms, grouped(mask, r.mean(2).T), r)
            }
        print(name, "fraction_outcome  visual  changed  death  payoff")
        for w in terms:
            print(
                w, *["%.6f" % out[name][k][str(w)]["delta"][0] for k in ["visual", "changed", "death", "pay"]]
            )
    write("weights", out)


if __name__ == "__main__":
    main()
