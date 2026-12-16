"""Exact policy expectations conditional on the same state, including marginal and no-information controls."""

from .common import F, OUT, dump, eye, make, measure, np, torch


def action_stats():
    r = dict(np.load(OUT / "decision.npz"))
    engine = dict(np.load(OUT / "engine.npz"))
    ep = r["ep"]
    assert len(set(ep)) == len(ep)
    probs = r["prob"].astype(float)
    pub = probs[:, 5]
    flat = np.full_like(pub, 1 / 49)
    probs[:, 9]
    y = r["actual"]
    support = engine["reward"][:, 1:]
    truth = support.mean(1)
    # Rank expected reward. Average choice regret under the exact categorical look distribution.
    predicted = r["expected"]
    winner = predicted.argmax(-1)
    regret = truth.max(1)[:, None] - np.take_along_axis(truth, winner, axis=1)
    acc = regret < 1e-6
    informative = np.ptp(truth, axis=1) > 1e-6
    # Proper scored log loss of the *recorded* outcome conditioned on its command.
    score = y.sum(-1)
    scored = {}

    def add(name, q):
        n = len(q)
        scores = {}

        def cohort(label, target, mask):
            def mu(dist):
                return (dist[: len(target)] * target).sum(1)

            count = np.arange(len(target))
            ids = ep[count]
            a = mu(q)
            scores[label] = dict(
                uniform=measure(ids, a, mask, mu(flat)),
                served=measure(ids, a, mask, mu(pub)),
                habit=measure(ids, a, mask, mu(q[mask.nonzero()[0]].mean(0)[None].repeat(len(q), 0)))
                if mask.any()
                else None,
            )

        for label, mask in [
            ("all", np.ones_like(informative)),
            ("informative", informative),
            ("selected", informative & (np.arange(256) < 128)),
            ("other", informative & (np.arange(256) >= 128)),
        ]:
            cohort("regret_" + label, regret, mask)
            cohort("best_" + label, acc, mask)
            cohort("mean_abs_reward_error_" + label, abs(predicted - truth[:, None]).mean(-1), mask)
        for label, mask in [
            ("engine", np.arange(n) < 256),
            ("ordinary", (np.arange(n) >= 256) & (np.arange(n) < 384)),
            ("ending", np.arange(n) >= 384),
            ("terminal", r["d"]),
            ("zero_reward", (r["r"] == 0) & ~r["d"]),
            ("nonzero", (r["r"] != 0) & ~r["d"]),
        ]:
            for k, z in [("joint", score), ("reward", y[:, :, 0]), ("continuation", y[:, :, 1])]:
                cohort(k + "_" + label, z, mask)
        scored[name] = scores

    for i in range(10):
        add(str(i + 1), probs[:, i])
    add("uniform", flat)
    for name, weights in [("outcome", r["scores"][:, 5, :, 0]), ("visual", r["scores"][:, 5, :, 1])]:
        add(name, torch.tensor(weights / 0.125).softmax(-1).numpy())
    # Regret and action-sensitive upper bound. No oracle is a usable policy.
    ids = ep[:256]
    guard = informative
    audit = dict(
        games=256,
        informative=int(guard.sum()),
        best_all_looks=measure(ids, acc.all(1), guard),
        best_at_some_look=measure(ids, acc.any(1), guard),
        look_changes_action=measure(ids, np.ptp(winner, axis=1) > 0, guard),
        best_regret=measure(ids, regret.min(1), guard),
        mean_random_action_regret=measure(ids, truth.max(1) - truth.mean(1), guard),
        action_independent=measure(ids, acc.mean(1), guard),
        best_vs_any=measure(ids, acc.any(1), guard, acc.mean(1)),
    )
    # Direct four-look vs all-window scoring on the same features. Compare centering, top-one and rank.
    m, _, ctl = make()
    gen = np.random.default_rng(100781)
    i = np.stack([gen.permutation(49)[:4] for _ in ep])
    x = torch.from_numpy(r["x"]).float()
    torch.from_numpy(r["prob"])
    groups = {}
    for tag, part in [("published", "published"), ("candidate", "candidate")]:
        E = eye(m, ctl, part)
        z = (x - E.mean) / E.std
        all_scores = E.head(z)
        sub = E.head(z[torch.arange(len(ep))[:, None], i])
        full = all_scores[torch.arange(len(ep))[:, None], i]

        def center(s):
            return s - s.mean(1, keepdim=True)

        agree = (sub.sum(2).argmax(1) == full.sum(2).argmax(1)).float()
        corr = F.cosine_similarity(center(sub).flatten(1), center(full).flatten(1), dim=1)
        groups[tag] = dict(
            relative_shift=float((center(sub) - center(full)).norm() / center(full).norm()),
            top_agreement=agree.mean(),
            cosine=corr.mean(),
        )
    dump("decisions", dict(checks=audit, heads=scored, four_vs_all=groups))
    for key in ("6", "10", "outcome", "visual"):
        print(
            key,
            [
                (
                    tag,
                    round(scored[key][tag]["uniform"]["mean"], 6),
                    round(scored[key][tag]["uniform"]["difference"], 6),
                )
                for tag in (
                    "best_informative",
                    "regret_informative",
                    "joint_ordinary",
                    "joint_nonzero",
                    "continuation_terminal",
                )
            ],
        )
    print(audit, groups)


if __name__ == "__main__":
    with torch.no_grad():
        action_stats()
