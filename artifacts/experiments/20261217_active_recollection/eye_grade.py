"""Decision-time value of a crop at fixed factual histories. All probability integrations exact over 49 candidates."""

from .core import np, Q, save, load, write, sys, log, se, C, S
from .look import fetch, ARMS


def trials():
    roles = load("sites_dev")["rows"]
    ep, t, reg, archive, expert, a, done, changed, dark, length = roles.T
    np.arange(len(t))

    def observations(key):
        return fetch("dev", key).numpy().astype(float)

    z = np.load(S.LABELS / "s0_dev_labels.npz")
    off = np.r_[0, z["ep_T"].astype(int).cumsum()[:-1]]
    off + np.arange(len(off))
    assert np.array_equal(z["t_action"][off[ep] + t], a)
    assert np.array_equal(~z["t_exogenous"][off[ep] + t].astype(bool), expert.astype(bool))
    c = observations("prob")
    avg = np.exp(c)
    np.testing.assert_allclose(avg.sum(2), 1, atol=2.0e-6)
    game = load("action")
    actual = game["y"].mean(-1)
    risk = game["died"].mean(-1)
    score = (avg * actual[:, None, :]).sum(-1)
    death = (avg * risk[:, None, :]).sum(-1)
    best = actual[:, None, :] >= actual.max(1)[:, None, None] - 1.0e-7
    optimal = (best * avg).sum(-1)
    learned = observations("published")
    outcomes = observations("multi")
    visible = observations("visual")
    repeat = observations("second")
    slice(None)
    active = expert > 0
    ordinary = reg & 1 != 0
    turned = changed > 0
    end = done > 0
    returntime = reg & 16 != 0
    kind = np.zeros((len(ep), 63), int)
    for e, g in enumerate(Q.G.episode_grids(dict(z))):
        j = np.where(ep == e)[0]
        kind[j] = g["grid"].reshape(-1, 63)[t[j]]
    kind[:, 31] = 0
    slot = kind[:, C.WIN.numpy().clip(max=62)] * (C.WIN.numpy()[None] < 63)

    def include(v):
        return (slot == v).any(-1)

    masks = {}
    values = {}

    def metric(key, x, use):
        masks[key] = use
        values[key] = x
        assert np.isfinite(x[use]).all(), key

    metric("visual", (visible + repeat) / 2, ordinary)
    metric("visual_first", visible, ordinary)
    metric("visual_second", repeat, ordinary)
    metric("visual_return", (visible + repeat) / 2, returntime)
    metric("visual_return_dark", (visible + repeat) / 2, returntime & (dark > 0))
    metric("reward", observations("outcome"), ~turned & ~end)
    metric("changed_reward", observations("outcome"), turned & ~end)
    metric("terminal", observations("continuation"), end)
    metric("alive", observations("continuation"), ~end)
    metric("joint", outcomes[:, :, 0], ordinary)
    metric("event_joint", outcomes[:, :, 0], turned & ~end)
    metric("terminal_joint", outcomes[:, :, 0], end)
    metric("motor", observations("motor"), ordinary & active)
    metric("motor_all", observations("motor"), active)
    metric("motor_return", observations("motor"), returntime & active)
    metric("judge", observations("judge"), ordinary & active)
    metric("judge_all", observations("judge"), active)
    metric("imitated", observations("chosen") == a[:, None], ordinary & active)
    metric("imitated_all", observations("chosen") == a[:, None], active)
    metric("payoff", score, ordinary)
    metric("early_return", score, returntime)
    metric("payoff_difference", score, ordinary & (np.ptp(actual, axis=1) > 0.01))
    metric("payoff_all", score, np.ones_like(ordinary))
    metric("payoff_night", score, ordinary & (dark > 0))
    metric("death", death, end)
    metric("optimal", optimal, ordinary & (np.ptp(actual, axis=1) > 0.01))
    for k in range(1, len(Q.G.KINDS) + 1):
        m = include(k)
        metric(Q.G.KINDS[k - 1], m, m.any(1))
    metric("hud", (C.WIN.numpy() >= 63).any(1)[None].repeat(len(ep), 0), ordinary)
    metric("blur_motor", observations("motor") - observations("blur_motor"), ordinary & active)
    metric(
        "blur_reward",
        outcomes[:, :, 0] - observations("blur_outcome") - observations("blur_continuation"),
        ordinary,
    )
    metric(
        "blur_on_death",
        outcomes[:, :, 0] - observations("blur_outcome") - observations("blur_continuation"),
        end,
    )
    for k in [1, 2, 4, 8, 16]:
        ok = ordinary & np.isfinite(outcomes[:, 0, k - 1])
        metric(f"next_{k}", outcomes[:, :, k - 1], ok)
    for j in [1, 4, 8]:
        allow = ~z["t_exogenous"][off[ep] + np.minimum(t + j, length - 1)].astype(bool)
        metric(f"motor_{j}", observations("delay" + str(j)), ordinary & allow & (t + j < length))
    metric("followup", np.nansum(outcomes[:, :, 1:8], axis=2), ordinary)
    fetch("dev", "errs").numpy()
    return ep, values, masks, learned


def probs(z):
    x = z.astype(float) / 0.125
    q = np.exp(x - x.max(2, keepdims=True))
    return (q / q.sum(2, keepdims=True)).mean(0)


def choices(published):
    base = dict(uniform=np.full_like(published, 1 / 49), published=published)
    settings = {}
    for arm, (_, objective) in ARMS.items():
        z = load("logits_" + arm)
        for cond, pred in z.items():
            name = arm + ("_prior" if cond == "prior" else "")
            x = pred[:, :, :, 0] + pred[:, :, :, 1]
            if objective == "motor":
                base[name + "_info"] = probs(x)
                base[name + "_action"] = probs(pred[:, :, :, 2])
                x = x / 2 + pred[:, :, :, 2]
            base[name] = probs(x)
            if cond == "factual":
                settings[arm] = dict(
                    entropy=float(np.mean(np.exp(-(base[name] * np.log(base[name].clip(1e-32))).sum(1)))),
                    tv_versus_published=float(0.5 * abs(base[name] - published).sum(1).mean()),
                )
                if arm in ("current", "integrated"):
                    base[name + "_vision"] = probs(pred[:, :, :, 1])
                    base[name + "_outcome"] = probs(pred[:, :, :, 0])
    write("gaze_behavior", settings)
    return base


def aggregate(derived, masks, ep, compare, save_as):
    # One joint episode resampling per metric. Names are ordered as treatment minus reference.
    out = {left + "_vs_" + right: {} for left, right in compare}
    for key, sel in masks.items():
        if not sel.any():
            continue
        _, j = np.unique(ep, return_inverse=True)
        ids = j[sel]
        count = np.bincount(ids, minlength=len(np.unique(ep)))
        names = list(derived)
        ids1 = {k: i for i, k in enumerate(names)}
        x = np.stack(
            [np.bincount(ids, weights=derived[name][key][sel], minlength=len(count)) for name in names], 1
        )
        avg = x.sum(0) / count.sum()
        rng = np.random.default_rng(15121)
        samples = rng.integers(len(count), size=(2000, len(count)))
        hist = np.zeros((len(samples), len(count)), dtype=float)
        np.add.at(hist, (np.arange(len(samples))[:, None], samples), 1.0)
        estimates = (hist @ x) / (hist @ count)[:, None]
        for left, right in compare:
            u = ids1[left]
            v = ids1[right]
            ci = np.quantile(estimates[:, u] - estimates[:, v], [0.025, 0.975])
            out[left + "_vs_" + right][key] = dict(
                n=int(sel.sum()),
                games=int((count > 0).sum()),
                mean=avg[u],
                reference=avg[v],
                difference=avg[u] - avg[v],
                ci95=ci,
            )
    write(save_as, out)
    return out


def score(only=False):
    ep, v, m, p = trials()
    policies = dict(uniform=np.full_like(p, 1.0 / 49), published=p) if only else choices(p)
    results = {}
    for k, q in policies.items():
        np.testing.assert_allclose(q.sum(1), 1.0, atol=2.0e-6)
        results[k] = {name: (q * x).sum(1) for name, x in v.items()}
    key = "fixed" if only else "eye"
    comparisons = [(k, "uniform") for k in policies if k != "uniform"]
    if not only:
        comparisons += [(k, "published") for k in ARMS]
        comparisons += [
            ("integrated", "temporal"),
            ("integrated", "current"),
            ("temporal", "current"),
            ("pair_integrated", "pair_temporal"),
            ("pair_integrated", "integrated"),
            ("sparse", "integrated"),
            ("delayed", "integrated"),
            ("ordinary", "integrated"),
            ("act_integrated", "integrated"),
            ("act_current", "current"),
            ("act_integrated", "act_current"),
            ("act_integrated", "act_integrated_info"),
        ]
        comparisons += [(k, k + "_prior") for k in ARMS if k + "_prior" in policies]
    r = aggregate(results, m, ep, comparisons, key + "_contrasts")
    save(
        key + "_rows",
        episode=ep,
        **{"mask_" + u: x for u, x in m.items()},
        **{nm + "__" + k: w for nm, row in results.items() for k, w in row.items()},
    )
    save(key + "_policies", **policies)
    for name in ["published", "current", "integrated", "pair_integrated", "act_integrated"]:
        if name not in policies:
            continue
        log(
            name,
            {
                k: round(r[name + "_vs_uniform"][k]["difference"], 6)
                for k in ("visual", "changed_reward", "terminal", "motor", "judge", "payoff")
            },
        )
    x, y = v["visual_first"], v["visual_second"]
    rows = np.arange(len(ep))
    first = x.argmax(1)
    advantage = se(ep, y[rows, first], m["visual"], y.mean(1))
    q = se(ep, x.max(1), m["visual"], x.mean(1))
    a, b = [w - w.mean(1, keepdims=True) for w in (x, y)]
    support = {
        k: se(ep, w.max(1), m[k], w.mean(1))
        for k, w in v.items()
        if k in ["motor", "judge", "visual", "payoff", "terminal"]
    }
    write(
        "headroom",
        dict(
            probe_fixed=q,
            repeat=advantage,
            correlation=float(np.corrcoef(a[m["visual"]].flatten(), b[m["visual"]].flatten())[0, 1]),
            ceiling=support,
        ),
    )


if __name__ == "__main__":
    score("--fixed" in sys.argv)
