"""Attribute the forecast gains after balancing. No weight update or new training arm."""

from balanced_eval import S, populate, copy, STEPS, I, cache, torch, np, DEV, seeds, setup, assess
from pathlib import Path


@torch.no_grad()
def main():
    setup()
    m = I.model("control", DEV)
    d = populate(m, False)
    forward = copy(S.run_epoch, {}, [("5000", str(STEPS))])
    out = {}
    w = np.random.default_rng(45132).multinomial(24, np.full(24, 1 / 24), 10000)
    reference = np.load(cache / "prospective.npz")
    for tag in ("percept+latent+balanced", "percept+balanced"):
        x = {}
        for seed in seeds:
            net = S.Read(tag).to(DEV).eval()
            net.load_state_dict(
                torch.load(S.path(tag, seed).with_suffix(".pt"), map_location=DEV, weights_only=True)
            )
            for mode in ("intact", "deny", "cut", "flat"):
                a = forward(m, net, d, mode)[0]
                if mode == "intact":
                    np.testing.assert_allclose(a, reference[tag][seeds.index(seed)], atol=2e-5, rtol=0.0)
                x.setdefault(mode, []).append(a)
            print(tag, seed, flush=True)
        out[tag] = {}
        for name in ("deny", "cut", "flat"):
            dif = (np.stack(x["intact"]) - np.stack(x[name])).sum(3, dtype=float)
            values = dif.mean(2).reshape(3, 4, 24)
            out[tag][name] = {}
            for cond, v in zip(
                ["standard", "clocks", "damage", "both", "all"], [*values.transpose(1, 0, 2), values.mean(1)]
            ):
                out[tag][name][cond] = dict(
                    mean=float(v.mean()),
                    ci=np.quantile(w @ v.mean(0) / 24, [0.0125, 0.9875]).tolist(),
                    seeds=v.mean(1).tolist(),
                )
    S.save("access", out)
    for domain in ("alt", "dev"):
        if domain == "alt":
            d = S.dataset(m, 9, 13)
        for tag in ("percept+balanced", "percept+none+balanced", "percept+latent+balanced"):
            if domain != "alt":
                continue
            for seed in seeds:
                net = S.Read(tag).to(DEV).eval()
                net.load_state_dict(
                    torch.load(S.path(tag, seed).with_suffix(".pt"), map_location=DEV, weights_only=True)
                )
                a = {}
                for mode in ("intact", "cut") if "none" not in tag else ("intact",):
                    a[mode] = S.run_epoch(m, net, d, mode)[0]
                orig = np.load(cache / "balanced_alt.npz")[tag][seeds.index(seed)]
                np.testing.assert_allclose(a["intact"], orig, atol=2e-5, rtol=0)
                np.savez_compressed(cache / f"alt_{tag}_{seed}.npz", **a)
        args = ["percept+balanced", "percept+none+balanced", "percept+latent+balanced"]
        assess.grade(
            "confirmation_" + domain,
            args,
            [(args[0], args[1]), (args[2], args[1]), (args[2], args[0])],
            seeds,
            "alt" if domain == "alt" else None,
        )


if __name__ == "__main__":
    main()
