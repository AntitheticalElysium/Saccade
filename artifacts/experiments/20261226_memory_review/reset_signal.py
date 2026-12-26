"""Does the cue tell which reset it is? Compare to all recipient permutations with no new model passes.
Secondary read, after observing bias in one older-model light calibration.
"""

from paired import np, D, dump, bootstrap, ci


def measure(name):
    z = dict(np.load(D / f"illumination_{name}.npz"))
    a = z["target"].astype(float)
    y = z["truth"].astype(float)
    v = bootstrap(len(a)) / len(a)
    out = {}
    for key in ("on", "off", "early", "prior", "truth"):
        p = z[key].astype(float)
        if p.ndim == 2:
            p = p[:, None]
        rec = out[key] = {}
        target = y
        ms = ((p - target[:, None]) ** 2).mean((1, 2))
        # Compare recipient-aligned evidence to the same forecasts reassigned uniformly among resets.
        mean = p.mean(1)
        distances = ((mean[:, None] - target[None]) ** 2).mean(-1)
        # Mean residual against every reassigned target, retaining the original draw variance.
        cov = (v * (distances.T @ v.T).T).sum(1) - (v @ distances.diagonal())
        rec["permutation_gain"] = ci(cov)
        rec["centered_error"] = ci(v @ ms)
        rec["mean_variance"] = float(mean.var(0).mean())
        rec["true_variance"] = float(y.var(0).mean())
        rec["norms"] = np.quantile(np.linalg.norm(mean, axis=1), [0, 0.5, 1])

        def rank(values):
            x = values[a >= 0.5, None] - values[a < 0.5]
            h = ((x > 1.e-9) * 1.0) + 0.5 * (abs(x) <= 1.e-9)
            first, second = bootstrap(x.shape[0]) / x.shape[0], bootstrap(x.shape[1]) / x.shape[1]
            return ci(np.einsum("wi,ij,wj->w", first, h, second))

        scalar = mean @ z["beta"][:-1] + z["beta"][-1]
        rec["bright_rank"] = rank(scalar)
        rec["bright_score"] = float(scalar[a >= 0.5].mean())
        rec["dim_score"] = float(scalar[a < 0.5].mean())

        # No fit to the predictions. This further check uses the average bright minus dim reference
        # from all other real resets, a direction learned independently of the held-out observation.
        def difference(i):
            f = np.arange(len(y)) != i
            return y[f & (a >= 0.5)].mean(0) - y[f & (a < 0.5)].mean(0)

        proj = np.array([(mean[i] - z["off"][i].astype(float).mean(0)) @ difference(i) for i in range(len(y))])
        rec["towards_bright"] = rank(proj)
        print(
            name,
            key,
            "aligned-over-random",
            np.round(rec["permutation_gain"], 5),
            "bright",
            np.round(rec["bright_rank"], 3),
            "norm",
            np.round(rec["norms"], 3),
        )
    return out


if __name__ == "__main__":
    scores = {k: measure(k) for k in ("old", "new") if (D / f"illumination_{k}.npz").is_file()}
    dump("light_signal", scores)
