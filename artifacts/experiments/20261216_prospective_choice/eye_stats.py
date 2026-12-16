"""Episode cluster uncertainty over fixed checkpoint-7 eyes. Intervals use the pre-existing monitor games."""

from .lab import np, read, write, OUT, EF, data, save
import sys

names = ["original", "served", "slow", "refresh"]


def examine(start, stop):
    spec = read(OUT.parent / "release_spec.json")
    pairs = [data(f"eye{i:02d}") for i in range(start, stop)]
    z = {k: np.concatenate([q[k] for q in pairs]) for k in pairs[0]}
    for k in ("episode", "end", "ending", "reward"):
        for q in pairs[1:]:
            np.testing.assert_array_equal(q[k], pairs[0][k])
    visual = ~z["ending"]
    alive = ~z["end"]
    rw = z["reward"]
    groups = {
        "visual": (visual, "visual"),
        "reward": (alive & (rw == 0), "lp"),
        "changed_reward": (alive & (rw != 0), "lp"),
        "continued": (alive, "cl"),
        "termination": (~alive, "cl"),
    }
    stats = {}
    drift = {}
    for name, arm in enumerate(names):
        for alt in [None, 1, 0, 2]:
            if alt == name or (alt == 2 and name != 3):
                continue
            key = arm + "_" + ("uniform" if alt is None else names[alt])
            row = {}
            for category, (mask, field) in groups.items():
                target = z[str(name) + field]
                if alt is not None:
                    target = target - z[str(alt) + field]
                ids = z["episode"] if mask.ndim == 1 else np.broadcast_to(z["episode"][:, None], mask.shape)
                val = target[mask]
                u, inv = np.unique(ids[mask], return_inverse=True)
                sums = np.bincount(inv, val, minlength=len(u))
                counts = np.bincount(inv, minlength=len(u))
                take = np.random.default_rng(spec["seed"]).integers(len(u), size=(spec["bootstrap"], len(u)))
                draw = sums[take].sum(1) / counts[take].sum(1)
                a, b, c, d = np.quantile(draw, [0.025, 0.05, 0.95, 0.975])
                row[category] = dict(
                    mean=float(val.mean()),
                    lower=b,
                    upper=c,
                    lo025=a,
                    hi975=d,
                    episodes=len(u),
                    observations=len(val),
                )
                if category == "visual" and stop - start > 1:
                    pair = (
                        np.bincount((np.arange(len(val)) // (2 * len(u))) * len(u) + inv, val).reshape(
                            len(pairs), len(u)
                        )
                        / 2
                    )
                    np.testing.assert_allclose(pair.mean(0), sums / counts, atol=1e-7)
                    within = pair.var(0, ddof=1).mean() / len(pairs)
                    total = pair.mean(0).var(ddof=1)
                    drift[key] = dict(
                        var_sampling_share=within / total, se=np.sqrt(total / len(u)), means=pair.mean(1)
                    )
            stats[key] = row

    def status(name, lo, hi):
        def margin(k):
            return spec["visual_margin"] if k == "visual" else spec["outcome_margin"]

        uniform = stats[name + "_uniform"]
        compare = stats[name + "_served"]
        short = [k for k, v in uniform.items() if v[lo] < -margin(k)]
        harmed = [k for k, v in compare.items() if v[hi] < -margin(k)]
        return dict(pass_all=not short and not harmed, short=short, harm=harmed)

    result = {
        k: dict(usual=status(k, "lower", "upper"), split=status(k, "lo025", "hi975"))
        for k in ("original", "slow", "refresh")
    }
    for k in result:
        v = stats[k + "_uniform"]["visual"]
        print(start, stop, k, round(v["mean"], 6), round(v["lower"], 6), result[k]["usual"])
    return dict(status=result, stats=stats, variance=drift)


def main(partial=False):
    log = read(EF / "evaluate.json")
    assert all(
        v == [0.0, 0.0]
        for r in log["retrospective"].values()
        for v in r["parity_mean_and_lower_difference"].values()
    )
    out = dict(six=examine(0, 3))
    gap = 0.0
    for name, k in [("original", "original v4146"), ("slow", "slow"), ("refresh", "refresh")]:
        x = log["arms"][k]["against_v3521"]
        for field, tag in [
            ("candidate", name + "_uniform"),
            ("served", "served_uniform"),
            ("versus", name + "_served"),
        ]:
            for g, z in out["six"]["stats"][tag].items():
                gap = max(gap, max(abs(z[m] - x[field][g][m]) for m in ("mean", "lower", "upper")))
    print("parity", gap)
    out["first_six_max"] = gap
    if not partial:
        out.update(additional=examine(3, 12), all=examine(0, 12))
        pairs = [data(f"eye{i:02d}") for i in range(12)]
        save("eye_rows", **{k: np.stack([v[k] for v in pairs]) for k in pairs[0]})
    write("eye_six" if partial else "eye_results", out)


if __name__ == "__main__":
    main("--partial" in sys.argv)
