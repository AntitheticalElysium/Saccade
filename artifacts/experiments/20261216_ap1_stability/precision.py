"""Where does the monitor's visual uncertainty arise? Treat a reciprocal pair as one random trial."""

from .base import HERE, OUT, np, write


def main():
    out = {}
    for path in sorted(HERE.glob("monitor_*.json")):
        sample = np.load(OUT / (path.stem + ".npz"))
        values = sample["visual"].astype(float).reshape(3, 45, 2, 16)
        ep = sample["episode"].reshape(3, 45, 2, 16)
        interior = ~sample["ending"].reshape(3, 45, 2, 16)
        assert (ep == ep[:1, :, :1]).all() and (interior == interior[:1, :, :1]).all()
        pair = values.mean(2)[:, interior[0, :, 0]]
        assert len(np.unique(ep[0, :, 0][interior[0, :, 0]])) == pair.shape[1] == 362
        game = pair.mean(0)
        within = pair.var(0, ddof=1).mean() / len(pair)
        between = game.var(ddof=1)
        pick = np.random.default_rng(1210).integers(0, len(game), (4000, len(game)))
        lower = [np.quantile(pair[:k].mean(0)[pick].mean(1), 0.05) for k in [1, 2, 3]]
        out[path.stem] = dict(
            pair_mean=pair.mean(1),
            lower_two_four_six=lower,
            estimated_noise_share=within / between,
            observed_se=np.sqrt(between / len(game)),
            median=np.median(game),
            mean=game.mean(),
            fraction_positive=(game > 0).mean(),
        )
        print(path.stem, np.round(pair.mean(1), 7), round(within / between, 3))
    write("precision", out)


if __name__ == "__main__":
    main()
