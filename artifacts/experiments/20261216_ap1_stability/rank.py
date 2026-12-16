"""Finite-plan preference and return calibration on paired game draws. Score ties in expectation."""

from .base import A, parts, write, np, measure, save
import sys


def payoff(reward, done, discount):
    return reward * A.through(done) * discount ** np.arange(reward.shape[-1])


def mean_cost(f, truth):
    margin = f[..., 0] - f[..., 1]
    gain = truth[..., 0] - truth[..., 1]
    return 0.5 * (abs(gain) - np.sign(margin) * gain)


def rank(partial):
    multi = "--multi" in sys.argv
    r = parts("multi" if multi else "branch", None if partial else (12 if multi else 24))
    n = len(r["ep"])
    ep = r["ep"]
    game = parts("game")
    assert np.array_equal(r["act"], game["action"][:n])
    assert len(set(ep)) == n
    record = {}
    for discount in [0.997, 1.0]:
        true = payoff(game["reward"][:n, :, 1:], game["dead"][:n, :, 1:], discount)
        pred = payoff(r["mean"], r["death"], discount)
        sampled = payoff(r["rew"], r["death"], discount)
        for horizon in (1, 4, 8, 15):
            if discount == 1.0 and horizon != 15:
                continue
            y = true[..., :horizon].sum(-1)
            target = y.mean(2)
            guess = pred[..., :horizon].sum(-1)
            flip = guess.transpose(0, 1, 3, 2)
            # episode x draws x read x plan
            acc = flip.mean(1)
            diff = target[:, 0] - target[:, 1]
            info = np.abs(diff) > 1e-6
            strong = np.abs(diff) > 0.10
            scores = {}

            def compare(name, x, z, sel=None):
                scores[name] = measure(ep, x, sel, z)

            def gap(x):
                return x[..., 0] - x[..., 1]

            def correct(x):
                return (np.sign(gap(x)) * np.sign(diff) + 1) * 0.5

            def stakes(x):
                return mean_cost(x, target)

            def forecast(tag, choice):
                a, b = choice[:, 0], choice[:, 1]
                compare(tag + "_return", abs(a - target), abs(b - target))
                compare(tag + "_bias", a - target, b - target)
                compare(tag + "_mae_factual", abs(a[:, 0] - target[:, 0]), abs(b[:, 0] - target[:, 0]))
                compare(tag + "_mae_alternative", abs(a[:, 1] - target[:, 1]), abs(b[:, 1] - target[:, 1]))
                compare(tag + "_gap_error", abs(gap(a) - diff), abs(gap(b) - diff))
                compare(tag + "_regret", stakes(a), stakes(b))
                compare(tag + "_correct", correct(a), correct(b), info)
                compare(tag + "_correct_strong", correct(a), correct(b), strong)
                compare(tag + "_favor_recording", gap(a) > 0, gap(b) > 0)
                compare(
                    tag + "_optimism",
                    (a - target)[np.arange(n), a.argmax(1)],
                    (b - target)[np.arange(n), b.argmax(1)],
                )

            forecast("ensemble", acc)
            for j in range(flip.shape[1]):
                forecast("draw" + str(j), flip[:, j])
            forecast("sampled", sampled[..., :horizon].sum(-1).transpose(0, 1, 3, 2).mean(1))
            average = np.stack(
                [mean_cost(flip[:, j], target[:, None]) for j in range(flip.shape[1])], 1
            ).mean(1)
            compare("per_draw_regret", average[:, 0], average[:, 1])
            # Reference strategies. Choose only from the original pair. Compute observed policy's regret explicitly.
            fixed = np.maximum(0, -diff)
            random = abs(diff) / 2
            immediate = pred[:, :, :, :, 0].mean(1).transpose(0, 2, 1)[:, 0]
            compare("vs_coin", stakes(acc[:, 0]), random)
            compare("vs_recorded", stakes(acc[:, 0]), fixed)
            compare("vs_first", stakes(acc[:, 0]), stakes(immediate))
            compare(
                "vs_first_older",
                stakes(acc[:, 0]),
                stakes(immediate),
                np.isclose(true[..., 0].mean(2)[:, 0], true[..., 0].mean(2)[:, 1]),
            )
            compare("oracle_split", stakes(y[:, :, 0::2].mean(2)), stakes(y[:, :, 1::2].mean(2)))
            compare("real_values", target[:, 0], target[:, 1])
            compare("immediate_margin", abs(gap(immediate) - diff), abs(gap(acc[:, 0]) - diff))
            compare("drift_same_tape", abs(flip[:, 0, 0] - flip[:, 1, 0]), abs(flip[:, 0, 1] - flip[:, 1, 1]))
            switch = (gap(acc[:, 0]) > 0) != (gap(acc[:, 1]) > 0)
            scores["selection_flips"] = dict(
                n=n,
                all=int(switch.sum()),
                meaningful=int((switch & info).sum()),
                wins=int((stakes(acc[:, 0]) < stakes(acc[:, 1]) - 1e-6).sum()),
                losses=int((stakes(acc[:, 0]) > stakes(acc[:, 1]) + 1e-6).sum()),
            )
            tag = f"{discount}_{horizon}"
            if horizon == 15 and discount == 0.997 and not partial:
                save(
                    "multi_values" if multi else "plan_values",
                    ep=ep,
                    truth=target,
                    draws=flip,
                    immediate=immediate,
                    regret=np.stack([stakes(acc[:, 0]), stakes(acc[:, 1])], 1),
                )
            if multi:
                size = min(8, horizon)
                hinted = (r["ahead"][:, :, :size] * discount ** np.arange(size)).sum(-1)
                compare("vs_direct", stakes(acc[:, 0]), stakes(hinted))
                compare("vs_direct_gap", abs(gap(acc[:, 0]) - diff), abs(gap(hinted) - diff))
                compare("vs_direct_error", abs(acc[:, 0] - target), abs(hinted - target))
                compare("vs_direct_correct", correct(acc[:, 0]), correct(hinted), info)
                for size in [1, 2, 4]:
                    groups = flip.reshape(n, -1, size, 2, 2).mean(2)
                    costs = mean_cost(groups, target[:, None, None]).mean(1)
                    compare(f"block_{size}_regret", costs[:, 0], costs[:, 1])
            record[tag] = scores
            print(
                n,
                tag,
                scores["selection_flips"],
                [
                    (k, round(scores[k]["mean"], 4), round(scores[k]["reference"], 4))
                    for k in [
                        "ensemble_regret",
                        "ensemble_return",
                        "ensemble_correct",
                        "ensemble_gap_error",
                        "vs_first",
                        "vs_coin",
                    ]
                ],
            )
    if not partial:
        write("multi_plans" if multi else "plans", record)


if __name__ == "__main__":
    rank("--partial" in sys.argv)
