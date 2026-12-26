"""Reproduce the actual bootstrap in judge.py, resolve an unstable endpoint, and retain the separate-run numeric discrepancy."""

from forecast_metrics import native, groupset, receiver, estimate, ci, D, np
from paired import dump


def main():
    z, names, ids = native(2, blank=True)
    first = native(2)[0][ids, 0, :, 0]
    current = z[:, 0, :, 0]
    allvals = dict(
        own_difference=first - current, **{n: current - z[:, j, :, 0] for j, n in enumerate(names) if j > 0}
    )
    allvals.update(
        preview_minus_came=first - z[:, 1, :, 0],
        preview_minus_surprise=first - z[:, 2, :, 0],
        conditional_surprise=z[:, 1, :, 0] - z[:, 3, :, 0],
        conditional_pay=z[:, 2, :, 0] - z[:, 3, :, 0],
    )
    report = {}
    assert np.all(first[groupset["first64"][ids]] == current[groupset["first64"][ids]])
    for key in ["late", "all", "late_awake", "late_asleep"]:
        on = groupset[key][ids]
        den = on.sum(1)
        assert (den > 0).all()
        num = np.stack([np.where(on, m, 0).sum(1) for m in allvals.values()], axis=1)

        def ratio(indices):
            return num[indices].sum(1) / den[indices].sum(1)[:, None]

        original = ratio(np.random.default_rng(0).integers(len(ids), size=(4000, len(ids))))
        rng = np.random.default_rng(6429)
        stable = np.concatenate([ratio(rng.integers(len(ids), size=(2500, len(ids)))) for _ in range(80)])
        point = num.sum(0) / den.sum()
        stages = {}
        for i, name in enumerate(allvals):
            a = np.r_[point[i], np.quantile(original[:, i], [0.025, 0.975])]
            b = np.r_[point[i], np.quantile(stable[:, i], [0.025, 0.975])]
            drop = (num[:, i].sum() - num[:, i]) / (den.sum() - den)
            stages[name] = dict(
                original=a,
                more_draws=b,
                omit_range=[drop.min(), drop.max()],
                favors=float(np.mean(stable[:, i] > 0)),
            )
            if key == "late":
                print(
                    name,
                    np.round(1000 * a, 5),
                    np.round(1000 * b, 5),
                    np.round(np.array(stages[name]["omit_range"]) * 1000, 5),
                )
        report[key] = stages
    dump("field_precision", report)


if __name__ == "__main__":
    main()
