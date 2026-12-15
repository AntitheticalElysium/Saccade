from pathlib import Path
from functools import lru_cache
import json
import numpy as np

ROOT = Path(__file__).resolve().parent / "run"
DELTA = np.array([[0, 0], [-1, 0], [0, -1], [0, 1], [1, 0]])
SEEDS = [73034, 94673]


def dump(name, d):
    f = ROOT / (name + ".json")
    f.write_text(json.dumps(d, indent=1, allow_nan=False) + "\n")


def read(name):
    return json.loads((ROOT / (name + ".json")).read_text())


def load(name):
    return dict(np.load(ROOT / (name + ".npz")))


def eq(x, y):
    return (x == y).all(-1)


@lru_cache(None)
def boot(n):
    return np.random.default_rng(151999).multinomial(n, np.ones(n) / n, size=5000).astype(float)


def estimate(ep, a, mask=None, b=None, relative=False):
    a = np.asarray(a, dtype=float)
    if mask is None:
        mask = np.ones_like(a)
    mask = np.broadcast_to(mask, a.shape)
    groups, idx = np.unique(ep, return_inverse=True)

    def total(x):
        return np.bincount(idx, weights=np.asarray(x, dtype=float).reshape(len(ep), -1).sum(1))

    values = np.column_stack((total(mask * a), total(mask * (a if b is None else b)), total(mask)))
    sa, sb, n = values.sum(0)
    if not n or relative and sb == 0:
        return None
    q = boot(len(groups)) @ values
    q = q[q[:, 2] > 0]
    r = dict(n=int(n), games=int((values[:, 2] > 0).sum()), mean=sa / n)
    if b is None:
        samples = q[:, 0] / q[:, 2]
    else:
        r.update(ref=sb / n, diff=(sa - sb) / (sb if relative else n))
        if relative:
            q = q[q[:, 1] > 0]
        samples = (q[:, 0] - q[:, 1]) / q[:, 1 if relative else 2]
    r.update(ci=np.quantile(samples, [0.025, 0.975]).tolist())
    return r


def until(stops):
    return (np.cumsum(stops, axis=-1) - stops.astype(int)) == 0


def classify(ep, truth, prob):
    yes = prob >= 0.5
    ref = truth.astype(bool)
    return dict(
        acc=estimate(ep, yes == ref),
        moved=estimate(ep, yes, ref),
        blocked=estimate(ep, ~yes, ~ref),
        brier=estimate(ep, (prob - ref) ** 2),
    )


def action_results():
    z = load("facts")
    roots = read("roots")["roots"]
    A = [load(f"actions_{s}") for s in SEEDS]
    actions = {k: np.concatenate([a[k] for a in A]) for k in A[0]}
    x = actions
    f = {k: np.concatenate([v, v]) for k, v in z.items()}
    ep = np.array([e["ep"] for e in roots] * 2)
    g = np.array([e["cohort"] for e in roots] * 2)
    seed = np.repeat(SEEDS, len(roots))
    truth = f["pos"][:, :, 0] - f["initial"][:, None]
    active = slice(1, 5)
    steps = truth[:, active]
    moved = steps.any(-1)
    print("cohorts", np.unique(g, return_counts=True))
    d = {}
    for cohort, select in [
        ("all", np.ones(len(ep), bool)),
        ("ordinary", g == "ordinary"),
        ("interaction", g == "interaction"),
    ] + [(str(s), seed == s) for s in SEEDS]:
        result = {}
        ids = ep[select]

        def est(x, mask=None, **kw):
            return estimate(ids, x[select], None if mask is None else mask[select], **kw)

        errs = {}
        for case in ("reader", "blind", "read", "held", "direct", "belief", "native", "correction", "sensor"):
            if case in ("native", "correction", "sensor"):
                parent = "native" if case == "sensor" else case
                tok = DELTA[x[parent + "_tok"][:, :, :, 0]]
                cls = DELTA[x[parent + "_cls"][:, :, :, 0]]
                conf = x[parent + "_conf"][:, :, :, 0]
                if case == "sensor":
                    tok = cls = x["native_move"][:, :, :, 0]
                    conf = np.ones_like(conf)
            else:
                tok, cls = [DELTA[x[case + "_" + k]][:, :, None, :] for k in ("tok", "cls")]
                conf = x[case + "_conf"][:, :, None]
            hit = eq(tok, truth[:, :, None])
            both = hit & eq(cls, truth[:, :, None])
            valid = hit & conf
            y = hit[:, active]
            b = both[:, active]
            rows = np.arange(len(y))
            i = np.argmax(moved, 1)
            j = np.argmax(~moved, 1)
            mix = moved.any(1) & (~moved).any(1)
            feasible = moved.sum(1) >= 2
            second = np.argmax(moved & (np.arange(4)[None] != i[:, None]), 1)
            errs[case] = y[:, :, 0]
            r = dict(
                exact=est(y),
                both=est(b),
                strict=est(valid[:, active]),
                open=est(y, moved[:, :, None]),
                blocked=est(y, ~moved[:, :, None]),
                open_block_pair=est(y[rows, i] & y[rows, j], mix[:, None]),
                two_open_pair=est(y[rows, i] & y[rows, second], feasible[:, None]),
                all_four=est(y.all(1)),
                noop=est(hit[:, 0]),
                interaction=est(hit[:, 5]),
                correct_given_real_read=est(y, eq(DELTA[x["reader_tok"][:, active]], steps)[:, :, None]),
            )
            if case in ("blind", "read", "direct", "belief"):
                r["passes"] = [est(eq(DELTA[x[case + "_phase"][:, active, h]], steps)) for h in range(4)]
            result[case] = r
        for compare in ("direct", "belief", "held", "read"):
            result[compare]["vs_blind"] = estimate(ids, errs[compare][select], b=errs["blind"][select])
        for key in ("blind", "read"):
            pr = x[key + "_prob"][select, active]
            result[key]["probe"] = [classify(ids, moved[select], pr[:, :, k]) for k in range(pr.shape[-1])]
        result["prior"] = classify(
            ids, moved[select], 1 - (x["prior"][select, active] * ~x["atoms"][select, active].any(-1)).sum(-1)
        )
        if cohort == "interaction":
            changed = f["terrain"][:, 5, 0] != f["terrain"][:, 0, 0]
            assert changed[select].sum(1).min() > 0
            z0 = f["terrain"][:, 0, 0, None, :]
            z1 = f["terrain"][:, 5, 0, None, :]
            for arm in ("reader", "blind", "read", "direct", "belief", "native", "correction"):
                v = x[arm + "_kind"]
                if arm in ("native", "correction"):
                    v = v[:, :, :, 0]
                else:
                    v = v[:, :, None]
                success = v[:, 5] == z1
                wait = v[:, 0] == z0
                result[arm]["clear"] = est(success, changed[:, None])
                result[arm]["no_change"] = est(wait, changed[:, None])
                result[arm]["act_wait"] = est(wait & success, changed[:, None])
        # Same continuation commands, un-discounted sum, cumulative through sampled stop.
        for h in (1, 4):
            true = (f["reward"][..., :h] * until(f["end"][..., :h])).sum(-1)
            unique = true.ptp(axis=1) > 1e-6 if hasattr(true, "ptp") else np.ptp(true, axis=1) > 1e-6
            ranks = {}
            nll = {}
            for key in ("native", "correction"):
                score = (x[key + "_mean"][..., :h] * until(x[key + "_end"][..., :h])).sum(-1).mean(2)
                best = score.argmax(1)
                regret = true.max(1) - true[np.arange(len(ep)), best]
                ranks[key] = regret
                nll[key] = x[key + "_nll"][..., :h].mean(2)
                result[key][f"reward{h}"] = dict(
                    regret=est(regret, unique),
                    optimal=est(regret < 1e-6, unique),
                    mae=est(np.abs(score - true)),
                    nll=est(nll[key], until(f["end"][..., :h])),
                    random_regret=est(true.max(1) - true.mean(1), unique),
                )
            result[f"correction_regret{h}"] = estimate(
                ids, ranks["correction"][select], unique[select], b=ranks["native"][select]
            )
            result[f"correction_nll{h}"] = estimate(
                ids, nll["correction"][select], until(f["end"][select, ..., :h]), b=nll["native"][select]
            )
            if h == 1:
                assert np.array_equal(ranks["native"], ranks["correction"])
        d[cohort] = result
    dump("actions", d)
    for key in ("reader", "blind", "read", "held", "direct", "belief", "native", "sensor"):
        print(
            key,
            [
                round(d["all"][key][k]["mean"], 4)
                for k in ("exact", "both", "open", "blocked", "open_block_pair", "two_open_pair")
            ],
        )


if __name__ == "__main__":
    action_results()
