"""Post-hoc cross-decoding of the identity of an edited reward in corrected belief."""

from .core import np, restore, measure, write, log, save


def fit(x, y, key, reg):
    # No intercept. Reversing edits reverses both target and input.
    a = x[key]
    b = y[key]
    return np.linalg.solve(a.T @ a + reg * np.eye(x.shape[1]), a.T @ b)


def main():
    z = restore("rewards")
    e, t, u, v, j, k, i = z["table"].T
    t1 = t - u
    t2 = t - v
    # Temporal baseline has access to actual times, lag, order and an overcomplete basis of timescales.
    tt = np.geomspace(1, 2400, 32)

    def time(pos, age):
        return np.column_stack(
            [np.log1p(age), np.log1p(pos), np.exp(-pos[:, None] / tt), np.exp(-age[:, None] / tt)]
        )

    def unit(x):
        return x / np.linalg.norm(x, axis=1, keepdims=True).clip(1e-10)

    b = z["state"].astype(float)
    raw = b[:, 1] - b[:, 2]
    x = unit(raw)
    a = unit(time(u, t1) - time(v, t2))
    y = np.eye(22)[j] - np.eye(22)[k]
    pair = np.minimum(j, k) * 22 + np.maximum(j, k)
    order = (u < v) == (j < k)
    rng = np.random.default_rng(171213)
    groups = np.unique(e)
    bins = np.searchsorted(groups, e)
    fold = rng.permutation(len(groups))[bins] % 5

    def test(x, exclude, reg):
        score = np.zeros(len(j))
        for f in range(5):
            consider = np.where(fold == f)[0]
            train = fold != f
            if not exclude:
                coef = fit(x, y, train, reg)
                score[consider] = ((x[consider] @ coef) * y[consider]).sum(1)
                continue
            for p in np.unique(pair[consider]):
                use = (fold == f) & (pair == p)
                coef = fit(x, y, train & (pair != p), reg)
                score[use] = ((x[use] @ coef) * y[use]).sum(1)
        return score

    def grade(w):
        return (np.sign(w) + 1) / 2

    pred = test(x, False, 1.0)
    timing = test(a, False, 1.0)
    other = test(x, True, 1.0)
    other_t = test(a, True, 1.0)
    body = unit(b[:, 1] - b[:, 0]) - unit(b[:, 2] - b[:, 0])
    single = test(body, True, 1.0)
    exact = np.linalg.norm(raw, axis=1) == 0

    # Balance number of rows using a fixed random subset of the majority order in each pair.
    def balanced(m):
        out = np.zeros(len(j), bool)
        for p in np.unique(pair[m]):
            groups = [np.where(m & (pair == p) & (order == k))[0] for k in (False, True)]
            n = min(map(len, groups))
            if n >= 20:
                for g in groups:
                    out[rng.choice(g, n, replace=False)] = True
        return out

    out = {}
    allrows = i >= -1
    pairs = np.where(
        (np.bincount(pair[order], minlength=484) >= 20) & (np.bincount(pair[~order], minlength=484) >= 20)
    )[0]
    masks = dict(
        real=i < 0,
        plans=i >= 0,
        long=np.minimum(t1, t2) > 96,
        near=abs(u - v) <= 12,
        balanced=balanced(allrows),
        close=balanced(abs(t1 - t2) <= 25),
        past_actions=balanced(i >= 0),
        permanent=balanced(np.isin(j, [0, 3, 9, 17, 18]) & np.isin(k, [0, 3, 9, 17, 18])),
    )
    for p in pairs:
        masks[str(p // 22) + "_" + str(p % 22)] = pair == p
    for name, m in masks.items():
        out[name] = dict(
            tied=measure(e, exact, m),
            decoded=measure(e, grade(pred), m, grade(timing)),
            different=measure(e, grade(other), m, grade(other_t)),
            norm=float(np.median(np.linalg.norm(raw[m], axis=1))) if m.any() else None,
            normalized=measure(e, grade(single), m, grade(other_t)),
        )
        if name in ("balanced", "permanent", "close"):
            log(name, out[name])
    write("identity", out)
    save(
        "events",
        rows=z["table"],
        order=order,
        pair=pair,
        timing=timing,
        raw=pred,
        exclude=other,
        exclude_t=other_t,
        matched=masks["balanced"],
        near=masks["close"],
        norm=np.linalg.norm(raw, axis=1),
    )


if __name__ == "__main__":
    main()
