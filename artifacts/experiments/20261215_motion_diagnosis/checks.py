"""Reader reliability and conditional accuracy on real forks, plus movement-only outcome tests."""

from .metrics import read, load, dump, until, estimate, eq, DELTA, SEEDS
import numpy as np


def frame_tests(x, f, ep):
    truth = (f["pos"][:, 1:5, 0] - f["initial"][:, None])[:, :, None, :]
    sampled = x["native_move"][:, 1:5, :, 0]
    valid = x["reader_conf"][:, 1:5, None]
    true_reader = eq(DELTA[x["reader_tok"][:, 1:5, None]], truth)
    okay = eq(sampled, truth)
    real = eq(DELTA[x["native_tok"][:, 1:5, :, 0]], truth)
    sensed = eq(DELTA[x["native_tok"][:, 1:5, :, 0]], sampled)
    forced = eq(DELTA[x["correction_tok"][:, 1:5, :, 0]], truth)
    strong = x["native_conf"][:, 1:5, :, 0]
    conflict = strong & ~sensed
    out = dict(
        strong_false_alarm=estimate(ep, ~true_reader, valid),
        reader_confident=estimate(ep, valid),
        nominal_error=estimate(ep, ~okay),
        scene_matches_on_conflict=estimate(ep, real, conflict),
        game_step_matches_on_conflict=estimate(ep, okay, conflict),
        real_reader_accurate_on_conflict=estimate(ep, np.broadcast_to(true_reader, conflict.shape), conflict),
        conflict=estimate(ep, conflict),
        corrected_delta=estimate(ep, forced, b=real),
    )
    for k, m in [
        ("sample_failed", ~okay),
        ("sample_worked", okay),
        ("blocked_prior_failed", ~okay & ~truth.any(-1)),
        ("strong_where_prior_wrong", valid & true_reader & ~okay),
    ]:
        out[k] = {
            "scene": estimate(ep, real, m),
            "follow_prior": estimate(ep, sensed, m),
            "correction": estimate(ep, forced, m, b=real),
        }

    # Match against actual first-step renders and terrain without using any shift classifier.
    def rgb(label):
        return x[label + "_mse"][:, 1:5, :, 0]

    def cells(label):
        return (x[label + "_kind"][:, 1:5, :, 0] == f["terrain"][:, 1:5, None, 0]).mean(-1)

    for label, mask in [
        ("all_images", None),
        ("mistaken_prior", ~okay),
        ("correct_prior", okay),
        ("strong_conflict", conflict),
    ]:
        out[label] = dict(
            rgb=estimate(ep, rgb("correction"), mask, b=rgb("native"), relative=True),
            terrain=estimate(ep, cells("correction"), mask, b=cells("native")),
            blocked=estimate(ep, np.broadcast_to(~truth.any(-1), real.shape), mask),
        )
    a = truth[:, :, 0]
    n = eq(x["sub_step"][:, 1:5], a)
    b = eq(sampled[:, :, 0], a)
    out["six_change"] = estimate(ep, n, b=b)
    out["six_drew"] = estimate(ep, eq(DELTA[x["sub_tok"][:, 1:5]], a), b=real[:, :, 0])
    out["both_roles"] = dict(probe=estimate(ep, n, ~a.any(-1), b=b))
    out["vs_history"] = {
        str(i): estimate(ep, (x["blind_prob"][:, 1:5, i] > 0.5) == a.any(2)) for i in (0, 4, 5, 6, 36, 37)
    }
    out["native_after_earlier"] = {}
    for version in ("blind", "read"):
        full = x[version + "_phase"][:, 1:5]
        out["native_after_earlier"][version] = dict(
            reversals=estimate(ep, full[:, :, 0] != full[:, :, -1]),
            gained=estimate(ep, eq(DELTA[full[:, :, -1]], a), b=eq(DELTA[full[:, :, 0]], a)),
        )
    return out


def values(x, f, ep):
    truth = (f["reward"] * until(f["end"])).sum(-1)
    out = {}
    for name, s in [
        ("six_choices", slice(None)),
        ("direction_only", slice(1, 5)),
        ("directions_wait", slice(0, 5)),
    ]:
        score = truth[:, s]
        meaningful = np.ptp(score, axis=1) > 1e-6
        out[name] = {
            "random_regret": estimate(ep, score.max(1) - score.mean(1), meaningful),
            "random_hit": estimate(ep, (score.max(1)[:, None] - score < 1e-6).mean(1), meaningful),
        }
        baseline = None
        for arm in ("native", "correction"):
            value = (x[arm + "_mean"][:, s] * until(x[arm + "_end"][:, s])).sum(-1).mean(-1)
            chosen = value.argmax(1)
            cost = score.max(1) - score[np.arange(len(ep)), chosen]
            out[name][arm] = {
                "regret": estimate(ep, cost, meaningful, b=baseline),
                "hit": estimate(ep, cost < 1e-6, meaningful, b=None if baseline is None else baseline < 1e-6),
            }
            baseline = cost
    return out


def main():
    roots = read("roots")["roots"]
    e = np.array([r["ep"] for r in roots])
    a = [load(f"actions_{s}") for s in SEEDS]
    for s, z in zip(SEEDS, a):
        z.update({"sub_" + k: v for k, v in load(f"switch_{s}").items()})
    x = {k: np.concatenate([q[k] for q in a]) for k in a[0]}
    f = {k: np.tile(v, (2,) + (1,) * (v.ndim - 1)) for k, v in load("facts").items()}
    ep = np.tile(e, 2)
    out = {"forks": frame_tests(x, f, ep), "values": values(x, f, ep)}
    print(out["forks"])
    print(out["values"]["direction_only"])
    dump("checks", out)


if __name__ == "__main__":
    main()
