"""Where does value bias arise? Use held action sequences, realized simulated damage, and generated creature occupancy."""

from .base import A, C, OUT, np, measure, write, parts, save
from .rank import payoff, mean_cost


def main():
    import sys

    multi = "--multi" in sys.argv
    r = parts("multi", 12) if multi else parts("branch")
    g = parts("game")
    ep = r["ep"]
    data = C.Data()
    x = A.load_parts("dream", 24)
    start = data.starts[ep] + x["offset"] + 95
    seen = np.load(OUT / "kinds.npz")
    old = seen["previous"]
    pressure = np.isin(old, [1, 3, 4])
    near = (pressure & (np.max(np.abs(C.Q.OFF), 1) <= 2)).any(1)
    known = pressure.any(1)
    g0 = g["reward"][:, :, 1:]
    end = g["dead"][:, :, 1:]
    live = A.through(end)
    hp = g["hp"][:, :, 1:].astype(int)
    before = np.concatenate(
        [np.broadcast_to(data.l["s_body"][start, 0, None, None, None], hp[..., :1].shape), hp[..., :-1]], -1
    )
    change = (hp - before) * 0.1
    achievement = g0 - change
    assert np.abs(achievement - np.round(achievement)).max() < 1e-5
    true = payoff(g0, end, 0.997).sum(-1).mean(2)
    harm = payoff(np.minimum(0, change), end, 0.997).sum(-1).mean(2)
    recover = payoff(np.maximum(0, change), end, 0.997).sum(-1).mean(2)
    benefit = payoff(achievement, end, 0.997).sum(-1).mean(2)
    np.testing.assert_allclose(true, benefit + recover + harm, atol=1e-6)
    model = payoff(r["mean"], r["death"], 0.997).sum(-1).mean(1)
    drawn = payoff(r["rew"], r["death"], 0.997).sum(-1).mean(1)
    assert model.shape == (len(ep), 2, 2)
    risk = np.minimum(0, g0) * live
    truth_death = end.any(-1).mean(2)
    truth_negative = (risk < 0).sum(-1).mean(2)
    truth_bonus = (live & (g0 >= 0.5)).sum(-1).mean(2)
    dream_death = r["death"].any(-1).mean(1)
    dream_negative = (A.through(r["death"]) & (r["rew"] < -0.05)).sum(-1).mean(1)
    dream_bonus = (A.through(r["death"]) & (r["rew"] >= 0.5)).sum(-1).mean(1)
    result = {}
    for label, sel in [
        ("all", np.ones(len(ep), bool)),
        ("near", near),
        ("seen", known),
        ("none", ~known),
        ("high_damage", harm.mean(1) < -0.1),
        ("bonus", benefit.mean(1) > 0.1),
        ("other", (harm.mean(1) >= -0.1) & (benefit.mean(1) <= 0.1)),
    ]:
        mask = sel[:, None]
        reported = {}
        for k, v, y in [
            ("total", model, true),
            ("sampled", drawn, true),
            ("death", dream_death, truth_death),
            ("negative", dream_negative, truth_negative),
            ("bonus", dream_bonus, truth_bonus),
        ]:
            reported[k] = dict(
                intact=measure(ep, v[:, :, 0], mask, y),
                blank=measure(ep, v[:, :, 1], mask, y),
                effect=measure(ep, v[:, :, 0], mask, v[:, :, 1]),
            )
        reported["accuracy"] = measure(ep, abs(model[:, :, 0] - true), mask, abs(model[:, :, 1] - true))
        reported["regret"] = measure(
            ep, mean_cost(model[:, :, 0], true), sel, mean_cost(model[:, :, 1], true)
        )
        result[label] = reported
        print(
            label,
            int(sel.sum()),
            [
                (k, round(info["intact"]["mean"], 4), round(info["intact"]["reference"], 4))
                for k, info in reported.items()
                if "intact" in info
            ],
        )
    # Difference: avoid reference-selection bias when comparing model damage versus simulator based on actual concentration.
    result["keys"] = dict(
        positive_reward=float((g0[live] >= 0.5).mean()), negative_reward=float((g0[live] < 0).mean())
    )
    save(
        "multi_components" if multi else "components",
        ep=ep,
        known=known,
        near=near,
        actual=true,
        harm=harm,
        recovered=recover,
        bonus=benefit,
        expect=model,
        sample=drawn,
        sim_neg=truth_negative,
        sim_end=truth_death,
        observed=dream_negative,
        termination=dream_death,
    )
    write("multi_returns" if multi else "returns", result)


if __name__ == "__main__":
    main()
