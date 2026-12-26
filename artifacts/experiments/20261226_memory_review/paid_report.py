"""Recipient-only event edit. Compare with the same exact payoff in the same life."""

from paired import D, dump, estimate, np, ci_diff


def main():
    c = np.load(D / "craftax_metadata.npz")
    w = np.load(D / "waking.npz")
    times = np.load(D / "matched_times.npz")["rows"]
    ok = times[..., 0] >= 0
    observed = w["woke"]
    tick = c["clock"]
    age = tick - times[..., 0]
    att = c["sleep"]
    zero = c["reward"] == 0
    sets = {
        "all": ok,
        "repeat": ok & observed,
        "awake": ok & ~att,
        "sleep": ok & att & ~observed,
        "repeat_zero": ok & observed & zero,
        "repeat_cost": ok & observed & ~zero,
        "far": ok & observed & (age >= 256),
        "very_far": ok & observed & (age >= 500),
        "near": ok & observed & (age < 256),
    }
    ids = np.repeat(np.arange(len(ok))[:, None], ok.shape[1], axis=1)
    out = {}
    for variant in ("new", "old"):
        f = D / f"matched_{variant}.npz"
        if not f.is_file():
            continue
        z = np.load(f)
        values = z["lp"].transpose(1, 0, 2, 3).astype(float)
        delta = values[:1] - values
        assert np.all(delta[:, ~ok] == 0)
        names = z["names"].tolist()
        d = out[variant] = dict(max_baseline_error=z["deviation"].max())
        odds = delta[..., 0] - delta[..., 1]
        actual = delta[..., 0]
        score = {"intact": -values[0, :, :, 0], "intact_odds": values[0, :, :, 1] - values[0, :, :, 0]}
        for n, a in zip(("actual", "log_odds"), (actual, odds)):
            for j in range(1, len(names)):
                score[n + "_" + names[j]] = a[j]
            score[n + "_relative"] = a[1] - 0.5 * (a[2] + a[3])
            for i in (2, 3):
                score[n + "_over_" + names[i]] = a[1] - a[i]
        score["same_earlier_age"] = tick - times[..., 1]
        score["wake_age"] = tick - times[..., 0]
        score["same_later_age"] = tick - times[..., 2]
        for j, tag in enumerate(("event", "earlier", "later", "night", "awake")):
            score["weight_" + tag] = z["weights"][:, :, j, 0].astype(float)
        if variant == "new":
            earlier = np.load(D / "events.npz")
            gap = abs(values[0][ok] - earlier["own"][ok])
            d.update(numerical_mean=float(gap.mean()), numerical_max=float(gap.max()))
            prev = score
        else:
            for a in (
                "actual_relative",
                "log_odds_relative",
                "actual_event",
                "log_odds_event",
                "intact",
                "intact_odds",
            ):
                score["new_less_old_" + a] = prev[a] - score[a]
        for key, on in sets.items():
            v = estimate([a[on] for a in score.values()], ids[on])
            row = d[key] = dict(n=int(on.sum()), worlds=len(np.unique(ids[on])), **dict(zip(score, v)))
            if key in ("repeat", "far", "repeat_zero", "awake"):
                print(
                    variant,
                    key,
                    row["n"],
                    *[
                        k + " %.5f [%.5f,%.5f]" % tuple(row[k])
                        for k in (
                            "actual_event",
                            "actual_relative",
                            "log_odds_event",
                            "log_odds_relative",
                            "weight_event",
                            "weight_earlier",
                            "weight_later",
                        )
                    ],
                )
    dump("paid_effect", out)


if __name__ == "__main__":
    main()
