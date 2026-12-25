"""Offline ranking of prospective benefit. No changes to deployed policies."""

from .core import np, restore, write, read, measure, log
from .dataset import branch
from .sweep import SEEDS, file


def factors(v):
    a = v.mean(0)
    s = np.sort(a, axis=1)
    return dict(
        uncertain=s[:, -2] - s[:, -1],
        low=-s[:, -1],
        disagreement=(v - v.mean(2, keepdims=True)).std(0).mean(1),
    )


def rank(task):
    selection = read("selection_" + task)
    x, y = selection["visible"], selection["winner"]
    vals = np.stack([restore(file(x, s, task).stem + "_valid")["pred"] for s in SEEDS])
    valid = branch("valid", task)["rows"][:, 2].numpy() == 0
    limits = {k: np.quantile(v, [0.25, 0.5, 0.75]) for k, v in factors(vals[:, valid]).items()}
    info = {}
    for tag in ["old", "5", "7"] if task == "old" else ["p", "q"]:
        cases = branch("dev", tag)
        r = cases["total"].numpy()
        e, _, sub = cases["rows"].numpy().T
        use = sub == 0
        a, b = [restore(f"pred_{task}_{tag}_{k}")["full"] for k in (x, y)]

        def choose(v):
            return r[np.arange(len(e)), v.mean(0).argmax(1)]

        delta = choose(b) - choose(a)
        row = dict(base=measure(e, choose(b), use, choose(a)))
        for factor, conf in factors(a).items():
            rs = {}
            for q, lim in zip([75, 50, 25], limits[factor]):
                run = conf > lim
                share = run[use].mean()
                # Center the two variables to account for estimating the budget itself.
                m = measure(e, (run - share) * (delta - delta[use].mean()), use)
                rs[q] = dict(
                    share=share,
                    gain=measure(e, delta * run, use),
                    extra=m,
                    executed=measure(e, delta, run & use),
                    skipped=measure(e, delta, ~run & use),
                )
            row[factor] = rs
        log(tag, row["base"], [(k, round(v[50]["gain"]["mean"], 4)) for k, v in row.items() if k != "base"])
        info[tag] = row
    write("consult_" + task, info)


if __name__ == "__main__":
    rank("old")
    rank("p")
