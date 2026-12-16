"""Lock plan scoring on calibration data. Compare case-by-case with actual DEV simulator returns."""

from .lab import OUT, save, data, write, read, np, torch, measure
from .decide import Planner, SEEDS, METHODS, predict, dataset
import sys


def utility(role):
    from .engine import load

    g = load(role)
    panel = data(role + "_panel")
    live = (g["dead"].cumsum(-1) - g["dead"]) == 0
    reward = g["reward"] * live
    total = (reward * (0.997 ** np.arange(5))).sum(3).mean(2)
    return dict(
        **panel,
        total=total,
        final=reward[:, :, :, -1].mean(2),
        early=(reward[:, :, :, :4] * (0.997 ** np.arange(4))).sum(3).mean(2),
        pos=(reward > 0.49).sum(-1).mean(-1),
        negative=np.minimum(reward, 0).sum(-1).mean(-1),
        death=(g["dead"].any(-1)).mean(-1),
        moves=(g["steps"].any(-1) * live).sum(3).mean(2),
    )


def choices(x, allow=None):
    if allow is not None:
        x = np.where(allow[None], x, -np.inf)
    hit = x == x.max(-1, keepdims=True)
    return hit / hit.sum(2, keepdims=True)


def metric(x, r, mask=None):
    p = choices(x, mask)

    def val(v):
        return (v[None] * p).sum(-1)

    pay = r["total"]
    valid = np.ones_like(pay, bool) if mask is None else mask
    # Some ordinary rows outside the restricted subset have no eligible action. They never enter its estimate.
    best = np.where(valid.any(-1), np.where(valid, pay, -np.inf).max(-1), 0.0)
    centered = x - x.mean(-1, keepdims=True)
    relative = pay - pay.mean(-1, keepdims=True)
    return {
        **{k: val(r[k]) for k in ["total", "final", "early", "pos", "negative", "death", "moves"]},
        "regret": best[None] - val(pay),
        "best": val(pay >= best[:, None] - 1e-6),
        "mse": ((centered - relative) ** 2).mean(2),
    }


def summarize(s, ys, mask):
    return {k: v[:, mask].mean(1) for k, v in metric(s, ys).items() if k in ["total", "mse", "regret"]}


def lock():
    d = utility("valid")
    m = d["rows"][:, 2] == 0
    summary = {}
    for method in METHODS:
        p = np.stack([data(f"validation_{method}_{s}")["out"][:, :, 0] for s in SEEDS])
        summary[method] = summarize(p, d, m)
        print(method, summary[method])
    ref = max(METHODS[:2], key=lambda x: summary[x]["total"].mean())
    cand = max(METHODS[2:], key=lambda x: summary[x]["total"].mean())
    write("selection", dict(winner=cand, ref=ref, arms=summary))
    print("locked", cand, ref)


def test():
    assert (OUT.parent / "selection.json").exists()
    dev = dataset("dev", field=True, truth=False)
    for method in METHODS:
        for seed in SEEDS:
            key = f"test_{method}_{seed}"
            if (OUT / (key + ".npz")).exists():
                continue
            net = Planner(method)
            net.load_state_dict(
                torch.load(OUT / f"fit_{method}_{seed}.pt", map_location="cpu", weights_only=True)["state"]
            )
            modes = ["full", "shift", "empty", "zero"] if method in METHODS[2:] else ["full"]
            z = {k: predict(net, dev, k).numpy()[:, :, 0] for k in modes}
            save(key, **z)
            print(method, seed)
    del dev
    report()


def report():
    selection = read(OUT.parent / "selection.json")
    winner = selection["winner"]
    ref = selection["ref"]
    d = utility("dev")
    ep, t, index = d["rows"].T
    scores = {}
    for method in METHODS:
        runs = [data(f"test_{method}_{seed}") for seed in SEEDS]
        for k in runs[0]:
            scores[method if k == "full" else method + "_" + k] = np.stack([v[k] for v in runs])
    scores["uniform"] = np.zeros_like(scores[ref])
    known = d["ages"] > 8
    results = {}
    grouped = dict(
        ordinary=(index == 0, None),
        enriched=(index == 1, None),
        clear=(index == 1, d["clear"]),
        ordinary_known=((index == 0) & known.any(1), None),
        ordinary_recentonly=((index == 0) & ~known.any(1), None),
        ordinary_archived=((index == 0) & d["eligible"], d["clear"]),
        ordinary_late=((index == 0) & (t >= 148), None),
        ordinary_early=((index == 0) & (t < 148), None),
    )
    contrasts = [
        (winner, ref),
        (winner, "visible"),
        (winner, "current"),
        (winner, winner + "_empty"),
        (winner, winner + "_shift"),
        (winner, winner + "_zero"),
        ("address", "visible"),
        ("query", "visible"),
        ("address", "current"),
        ("query", "current"),
        ("query", "query_shift"),
        ("address", "address_shift"),
    ]
    for name, (use, mask) in grouped.items():
        out = {}
        z = {k: metric(x, d, mask) for k, x in scores.items()}
        pay = d["total"] if mask is None else np.where(mask, d["total"], -np.inf)
        out["oracle"] = measure(ep, np.where(use, pay.max(1), 0.0), use)
        out["any_advantage"] = measure(ep, pay.max(1) - z["uniform"]["total"][0] > 1e-6, use)
        out["arms"] = {k: {key: v[:, use].mean(1) for key, v in row.items()} for k, row in z.items()}
        out["contrast"] = {}
        for m, base in contrasts:
            k = m + "_" + base
            if k in out["contrast"]:
                continue
            diff = {
                key: measure(ep, v.mean(0), use, z[base][key].mean(0))
                for key, v in z[m].items()
                if name in ("ordinary", "clear") or key == "total"
            }
            delta = z[m]["total"] - z[base]["total"]
            diff["changed"] = [
                int(
                    (
                        choices(scores[m], mask)[s, use].argmax(-1)
                        != choices(scores[base], mask)[s, use].argmax(-1)
                    ).sum()
                )
                for s in range(len(SEEDS))
            ]
            diff["wins"] = (delta[:, use] > 1e-6).sum(1)
            diff["losses"] = (delta[:, use] < -1e-6).sum(1)
            diff["per_seed"] = delta[:, use].mean(1)
            out["contrast"][k] = diff
        results[name] = out
        print(name, out["contrast"][winner + "_" + ref]["total"])
    save("dev_scores", **scores, **d)
    write("decisions", results)


if __name__ == "__main__":
    if "--lock" in sys.argv:
        lock()
    elif "--report" in sys.argv:
        report()
    else:
        test()
