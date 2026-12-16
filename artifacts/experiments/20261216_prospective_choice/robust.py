"""Compare current-only, prospective and displaced query effects, clustered by episode."""

from .lab import np, measure, save, data, write, read, OUT
from .judge import metric, utility
from .decide import METHODS, SEEDS


def center(z):
    return z - z.mean(-1, keepdims=True)


def scores(role):
    if role == "valid":
        o = {k: np.stack([data(f"validation_{k}_{seed}")["out"][:, :, 0] for seed in SEEDS]) for k in METHODS}
    else:
        o = {k: v for k, v in data("dev_scores").items() if k.startswith(METHODS)}
    p = data("passive_" + role)
    o.update({"local_" + k: v for k, v in p.items()})
    return o


def fit(inputs, ids, train, valid, truth):
    a = np.stack([center(train[k].mean(0)) for k in inputs], -1)[ids]
    x = a.reshape(-1, len(inputs))
    scale = x.std(0)
    x = x / scale
    y = center(truth[ids]).flatten()
    w = np.linalg.solve(x.T @ x + len(x) * 0.01 * np.eye(len(inputs)), x.T @ y) / scale
    return w, np.stack([center(valid[k].mean(0)) for k in inputs], -1) @ w


def main():
    v = utility("valid")
    d = utility("dev")
    val = scores("valid")
    test = scores("dev")
    sel = read(OUT.parent / "selection.json")
    e, at, category = d["rows"].T
    base = sel["ref"]
    win = sel["winner"]
    comb = ["visible", "current", "local_visible"]
    weights = {}
    for method, inputs in [("plain", comb), ("extended", comb + ["query", "address", "local_true"])]:
        w, s = fit(inputs, v["rows"][:, 2] == 0, val, test, v["total"])
        weights[method] = dict(zip(inputs, w))
        test[method] = s[None]
        if method == "extended":
            pairs = inputs[:3] + ["query_shift", "address_shift", "local_shift"]
            sham = np.stack([center(test[k].mean(0)) for k in pairs], -1) @ w
            test["sham"] = sham[None]
    test["nomemory_six"] = np.concatenate([test["visible"], test["current"]]).mean(0, keepdims=True)
    for k in ("visible", "current", "address", "query"):
        test[k + "_ensemble"] = test[k].mean(0, keepdims=True)
    pairs = [
        (win + "_ensemble", "nomemory_six"),
        (win + "_ensemble", base + "_ensemble"),
        ("address_ensemble", "visible_ensemble"),
        ("query_ensemble", "current_ensemble"),
        ("extended", "plain"),
        ("extended", "sham"),
        ("extended", "nomemory_six"),
        ("extended", base + "_ensemble"),
        ("local_true", "local_visible"),
        ("local_true", "local_shift"),
        ("local_valueonly", "local_visible"),
        (win, "local_true"),
        (base, "local_true"),
        (win, base),
        (win, win + "_empty"),
        (win, win + "_shift"),
        ("query", "query_zero"),
    ]
    orig = category == 0
    aux = category == 1
    # Per-state mask. Positive and negative groups depend on actual outcomes and are descriptive only.
    active = np.ptp(d["total"], axis=1) > 1.0e-6
    possible = np.ptp(d["pos"], axis=1) > 0.5
    mask_known = (d["ages"] > 8).any(1)
    previous = np.load(OUT.parent.parent / "20261216_aw1_readouts" / "run" / "pair_games.npz")["rows"][:, 0]
    earlier = np.load(OUT.parent.parent / "20261216_aw1_readouts" / "run" / "broad.npz")["ep"]
    untouched = ~np.isin(e, np.r_[previous, earlier])
    out = {}

    for group, mask, opts in [
        ("ordinary", orig, None),
        ("other_games", orig & untouched, None),
        ("available", orig & mask_known, None),
        ("recent_or_unseen", orig & ~mask_known, None),
        ("first", orig & (at < 128), None),
        ("later", orig & (at >= 128), None),
        ("enriched", aux, None),
        ("enriched_clear", aux, d["clear"]),
        ("informative", orig & active, None),
        ("positives", orig & possible, None),
    ]:
        table = {k: metric(x, d, opts) for k, x in test.items()}
        row = {
            "random": float(np.where(mask, d["total"].mean(1), 0).sum() / mask.sum())
            if opts is None
            else float((d["total"] * opts).sum(1)[mask].__truediv__(opts.sum(1)[mask]).mean())
        }
        for a, b in pairs:
            tag = a + "_vs_" + b
            keys = (
                ["total", "final", "early", "pos", "negative", "death", "moves", "best", "regret", "mse"]
                if group in ("ordinary", "enriched_clear")
                else ["total"]
            )
            valx = {k: measure(e, table[a][k].mean(0), mask, table[b][k].mean(0)) for k in keys}
            net = table[a]["total"] - table[b]["total"]
            valx["fit_means"] = net[:, mask].mean(1)
            valx["net_gain"] = net.mean(0)[mask].sum()
            valx["better"] = int((net.mean(0)[mask] > 1e-6).sum())
            valx["worse"] = int((net.mean(0)[mask] < -1e-6).sum())
            row[tag] = valx
        out[group] = row
        if group in ("ordinary", "other_games", "enriched_clear"):
            print(group, [round(row[a + "_vs_" + b]["total"]["difference"], 4) for a, b in pairs])
    save("secondary", **test)
    write("robust", dict(weights=weights, contrasts=out))


if __name__ == "__main__":
    main()
