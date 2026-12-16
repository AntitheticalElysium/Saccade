"""Fixed inputs, change only which movement is drawn. Does changing sampling improve the conditional distribution?"""

from .base import C, A, measure, parts, write, np, torch


@torch.no_grad()
def main():
    x = A.load_parts("dream", 24)
    games = parts("game")
    prior = C.prior()
    ep = x["ids"]
    actual = x["target"]
    move = x["action"]
    goal = games["move"][:, 0, 1:]
    alive = A.through(games["dead"][:, 0, 1:])
    good = alive & A.through(~A.same(actual[:, None], goal))
    refs = good.sum(1)
    chance = (goal.any(-1) * good).sum(1) / refs.clip(min=1)
    eligible = (move >= 1) & (move <= 4)
    rows = (
        eligible & (refs >= 32) & A.through(~A.same(actual, x["sample_step"])) & A.through(x["sample_death"])
    )
    report = {}
    for label in ["sample", "real", "sensed", "prior"]:

        def stack(start, col):
            a = x[col if label == "real" else label + "_" + ("p" if col == "factual" else "v")]
            return torch.from_numpy(np.concatenate((x[start][:, None], a[:, :-1]), 1)).float().flatten(0, 1)

        logp = prior(stack("before", "factual"), stack("light", "v"), torch.from_numpy(move.flatten()).long())
        probabilities = {}
        for t in [1.0, 0.75, 0.5, 0.01, 1.25, 1.5, 2.0]:
            lp = (logp / t).softmax(-1).numpy().reshape(len(ep), 15, -1)
            wait = (prior.protos == 0).all(-1).numpy()
            q = 1 - lp[..., wait].sum(-1)
            probabilities[t] = q
        b = probabilities[1.0]
        scoring = {}

        def brier(p):
            return (p - chance) ** 2

        def cross(p):
            return -(chance * np.log(np.maximum(p, 1e-6)) + (1 - chance) * np.log(np.maximum(1 - p, 1e-6)))

        def agree(p):
            return p * chance + (1 - p) * (1 - chance)

        for t, q in probabilities.items():
            groups = {}
            for region, cond in [
                ("all", rows),
                ("stable", rows & ((chance == 0) | (chance == 1))),
                ("uncertain", rows & (chance > 0) & (chance < 1)),
            ]:
                groups[region] = dict(
                    agreement=measure(ep, agree(q), cond, agree(b)),
                    squared=measure(ep, brier(q), cond, brier(b)),
                    nll=measure(ep, cross(q), cond, cross(b)),
                )
            scoring[str(t)] = groups
            if label == "sample":
                print(
                    label,
                    t,
                    [
                        (k, np.round([r["agreement"]["mean"], r["squared"]["mean"], r["nll"]["mean"]], 4))
                        for k, r in groups.items()
                    ],
                )
        report[label] = scoring
    write("sampling", report)


if __name__ == "__main__":
    main()
