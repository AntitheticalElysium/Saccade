"""Hold the real target at 15 steps while varying how far one imagines.
Account for bias by the signs and timing of sampled payoffs. This is a post hoc follow-up."""

import sys
from .base import parts, write, measure, np, save
from .rank import mean_cost, payoff


def main(multi):
    a = parts("multi", 12) if multi else parts("branch")
    g = parts("game")
    ep = a["ep"]
    assert len(ep) == len(set(ep)) == 192
    y = payoff(g["reward"][:, :, 1:], g["dead"][:, :, 1:], 0.997)
    z = payoff(a["mean"], a["death"], 0.997)
    labels = y.sum(-1).mean(2)
    value = z.mean(1).cumsum(-1).transpose(0, 2, 3, 1)
    cost = mean_cost(value, labels[:, None, None])
    target = labels[:, 0] - labels[:, 1]
    fixed = np.maximum(0, -target)
    control = np.abs(target) * 0.5
    idx = np.arange(15)
    q = {}
    usual = cost[:, 0, -1]
    for h in [1, 2, 4, 8, 12, 15]:
        k = cost[:, 0, h - 1]
        q["use_" + str(h)] = dict(
            vs_full=measure(ep, k, y=usual),
            vs_empty=measure(ep, k, y=cost[:, 1, h - 1]),
            vs_coin=measure(ep, k, y=control),
            vs_recording=measure(ep, k, y=fixed),
        )
        print(
            "decision",
            h,
            np.round([k.mean(), cost[:, 1, h - 1].mean(), *q["use_" + str(h)]["vs_full"]["ci95"]], 4),
        )

    def events(r, d):
        a = payoff(r, d, 0.997)
        return dict(
            total=a,
            big=np.where(r >= 0.5, a, 0),
            gain=np.where((r < 0.5) & (r > 0), a, 0),
            cost=np.where(r < 0, a, 0),
        )

    real = events(g["reward"][:, :, 1:], g["dead"][:, :, 1:])
    world = events(a["rew"], a["death"])
    assert np.allclose(world["big"] + world["gain"] + world["cost"], world["total"])
    profile = {}
    bykey = {}
    for j in ("total", "big", "gain", "cost"):
        e = real[j].mean(2)
        m = world[j].mean(1)
        for name, t in [
            ("all", idx >= 0),
            ("early", idx < 4),
            ("middle", (idx >= 4) & (idx < 8)),
            ("late", idx >= 8),
        ]:
            r = e[..., t].sum(-1)
            s = m[..., t].sum(-1)
            profile.setdefault(j, {})[name] = dict(
                intact=measure(ep, s[:, :, 0], y=r),
                prior=measure(ep, s[:, :, 1], y=r),
                recorded=measure(ep, s[:, 0, 0], y=r[:, 0]),
                alternate=measure(ep, s[:, 1, 0], y=r[:, 1]),
            )
        print(
            j,
            np.round(
                [
                    profile[j]["all"]["intact"]["mean"],
                    profile[j]["all"]["intact"]["reference"],
                    profile[j]["all"]["intact"]["difference"],
                    profile[j]["all"]["recorded"]["difference"],
                    profile[j]["all"]["alternate"]["difference"],
                ],
                4,
            ),
        )
    for b, tag in enumerate(["recorded", "alternate"]):
        sim = real["big"][:, b] > 0
        pred = world["big"][:, :, b, 0] > 0
        n = sim.any(-1).mean(1)
        evidence = sim.any(1)
        mean = pred.mean(1)
        sim.any(1) & (a["act"][:, b] == 5)
        valid = ~evidence
        bykey[tag] = dict(
            never_in_game=int((n == 0).sum()),
            invented_events=measure(ep, mean, valid),
            fraction_absent=float((mean * valid).sum() / mean.sum()),
            episodes_with_false_bonus=int(((n == 0) & pred.any((1, 2))).sum()),
            none_after_64=measure(ep, pred.sum(2).mean(1), n == 0),
            by_action={},
        )
        for k in np.unique(a["act"]):
            mask = a["act"][:, b] == k
            bykey[tag]["by_action"][int(k)] = dict(
                game_count=int(sim.sum(1)[mask].sum()),
                dream_count=int(pred.sum(1)[mask].sum()),
                exposure=int(mask.sum()),
                unsupported=int(pred.sum(1)[mask & valid].sum()),
            )
    name = "multi_horizons" if multi else "horizons"
    write(name, dict(horizon=q, bias=profile, support=bykey))
    save(name, ep=ep, labels=labels, value=value, regret=cost)


if __name__ == "__main__":
    main("--multi" in sys.argv)
