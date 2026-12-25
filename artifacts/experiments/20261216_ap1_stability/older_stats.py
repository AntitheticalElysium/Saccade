"""How much does retaining experience before the cut change immediate beliefs and self-fed action evaluation?"""

import sys
from .base import A, C, np, measure, parts, save, write
from .rank import payoff, mean_cost


def factual():
    x = A.load_parts("dream", 24)
    z = parts("life")
    ep = x["ids"]
    off = x["offset"]
    seq = np.argsort(z["take"])
    d = C.Data()
    result = {}
    t = d.starts[ep] + off + 95
    action = x["action"]
    old, latest = np.zeros_like(action, bool), np.zeros_like(action, bool)
    hit = np.zeros_like(old)
    for i, e in enumerate(ep):
        start = d.starts[e]
        j = t[i]
        bonus = np.diff(d.l["s_ach"][start : j + 16].astype(int), axis=0).sum(1)
        act = d.l["t_action"][start - e : j - e + 15]
        np.testing.assert_array_equal(act[-15:], action[i])
        hit[i] = bonus[-15:] > 0
        for u, a in enumerate(action[i]):
            events = (act == a) & (bonus > 0)
            old[i, u] = events[: off[i]].any()
            latest[i, u] = events[off[i] : off[i] + 95 + u].any()
    short = z["short"][seq]
    full = z["full"][seq]
    dh = np.diff(d.l["s_body"][t[:, None] + np.arange(16), 0].astype(int), axis=1)
    np.testing.assert_allclose(hit + 0.1 * dh, x["r"], atol=1e-6)
    result["large_reward_is_proxy"] = {
        "unlocks": int(hit.sum()),
        "threshold_disagreements": int((hit != (x["r"] >= 0.5)).sum()),
    }
    for name, mask in [
        ("all", np.full_like(old, True)),
        ("only_earlier", old & ~latest),
        ("recent", latest),
        ("none", ~old & ~latest),
        ("interact", action == 5),
        ("interact_old", old & ~latest & (action == 5)),
        ("other_old", old & ~latest & (action > 6)),
        ("no_bonus", ~hit),
        ("bonus", hit),
    ]:
        if not mask.any():
            continue
        result[name] = dict(
            shift=measure(ep, full[:, :, 1], mask, short[:, :, 1]),
            vs_game=measure(ep, full[:, :, 1], mask, hit),
            contribution=float((short[:, :, 1] - full[:, :, 1])[mask].sum() / 192),
            true=int(hit[mask].sum()),
        )
        r = result[name]
        print(
            name,
            r["shift"]["n"],
            r["true"],
            np.round([r["shift"]["reference"], r["shift"]["mean"], r["contribution"]], 5),
        )
    delta = (short[:, :, 0] - full[:, :, 0]) * 0.997 ** np.arange(15)
    result["errors"] = dict(
        value=measure(
            ep,
            abs((short[:, :, 0] * 0.997 ** np.arange(15)).sum(1) - (x["r"] * 0.997 ** np.arange(15)).sum(1)),
            y=abs((full[:, :, 0] * 0.997 ** np.arange(15)).sum(1) - (x["r"] * 0.997 ** np.arange(15)).sum(1)),
        ),
        max_contribution=float(np.abs(delta.sum(1)).max() / 192),
    )
    save(
        "factual",
        ep=ep,
        offset=off,
        hit=hit,
        old=old,
        recent=latest,
        act=x["action"],
        r=x["r"],
        **{k: z[k][seq] for k in z if k != "take"},
    )
    write("repeated", result)


def imagined():
    actual = parts("game")
    control = parts("multi", 12)
    long = parts("older", 12)
    old = A.load_parts("dream", 24)
    ep = old["ids"]
    for name in ("ep", "act"):
        np.testing.assert_array_equal(long[name], control[name])
    np.testing.assert_array_equal(ep, control["ep"])
    initial = old["offset"] == 0
    for metric in ["mean", "step", "death", "rew"]:
        np.testing.assert_array_equal(long[metric][initial], control[metric][initial, :2])
    result = {"zero_offset_matches": int(initial.sum())}
    values = payoff(actual["reward"][:, :, 1:], actual["dead"][:, :, 1:], 0.997)
    for hor in [1, 4, 8, 15]:
        target = values[..., :hor].sum(-1).mean(2)
        data = {}
        for key, arm in [("early", long), ("cut", control)]:
            p = payoff(arm["mean"][:, :2], arm["death"][:, :2], 0.997)[..., :hor].sum(-1).mean(1)
            event = (A.through(arm["death"][:, :2]) & (arm["rew"][:, :2] >= 0.5))[..., :hor].sum(-1).mean(1)
            w = target[:, 0] - target[:, 1]
            score = {}
            for j, k in enumerate(["intact", "blank"]):
                a = p[:, :, j]
                gap = a[:, 0] - a[:, 1]
                score[k + "_regret"] = mean_cost(a, target)
                score[k + "_mae"] = abs(a - target)
                score[k + "_bias"] = a - target
                score[k + "_large"] = event[:, :, j]
                score[k + "_gap"] = abs(gap - w)
                score[k + "_recorded"] = a[:, 0]
                score[k + "_alternate"] = a[:, 1]
                score[k + "_selection"] = (gap > 0) * 1.0
            data[key] = score
        before = data["cut"]
        after = data["early"]
        q = {k: measure(ep, after[k], y=before[k]) for k in before}
        for k in ["regret", "mae", "bias", "large", "gap"]:
            q["store_" + k] = measure(ep, after["intact_" + k], y=after["blank_" + k])
        q["conditional"] = measure(ep, after["intact_regret"], old["offset"] > 96, before["intact_regret"])
        print(
            hor,
            [
                (k, np.round([v["mean"], v["reference"], *v["ci95"]], 4))
                for k, v in q.items()
                if k in ("intact_regret", "intact_bias", "intact_mae", "store_regret")
            ],
        )
        result[str(hor)] = q
    decomposition = {}

    def components(z, d):
        flow = payoff(z, d, 0.997)
        return dict(
            negative=(flow * (z < 0)).sum(-1),
            small=(flow * ((z > 0) & (z < 0.5))).sum(-1),
            large=(flow * (z >= 0.5)).sum(-1),
            deaths=d.any(-1).astype(float),
            hits=(((d.cumsum(-1) - d) == 0) & (z < -0.05)).sum(-1),
        )

    eng = components(actual["reward"][:, :, 1:], actual["dead"][:, :, 1:])
    short = components(control["rew"][:, :2, :, 0], control["death"][:, :2, :, 0])
    carry = components(long["rew"][:, :2, :, 0], long["death"][:, :2, :, 0])
    for key in eng:
        corrected = carry[key].mean(1)
        game = eng[key].mean(2)
        decomposition[key] = dict(
            vs_short=measure(ep, corrected, y=short[key].mean(1)), vs_actual=measure(ep, corrected, y=game)
        )
    result["residual"] = decomposition
    write("older", result)


if __name__ == "__main__":
    if "--imagined" in sys.argv:
        imagined()
    else:
        factual()
