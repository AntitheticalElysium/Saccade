"""Exploratory follow-up. Separate how concentrated a policy is from how it orders its windows."""

from compare import np, odds, OLD, effects, metrics, pay, ordinary, demo, joint, motor, judge, grouped, write


def keep_shape(distribution, preference):
    order = np.argsort(preference, axis=2, kind="stable")
    dest = np.empty_like(distribution)
    np.put_along_axis(dest, order, np.sort(distribution, axis=2), axis=2)
    assert np.array_equal(np.sort(dest, axis=2), np.sort(distribution, axis=2))
    return dest


def run():
    # Preserve the exact 49 probability masses separately per seed and scene.
    metrics["pay_demo"] = (pay, ordinary & demo)
    metrics["pay_random"] = (pay, ordinary & ~demo)
    metrics["judge_random"] = (judge, ordinary & ~demo)
    s = {}
    comparisons = []
    diagnostics = {}
    for name in ("current", "integrated"):
        f = np.load(OLD / f"logits_act_{name}.npz")["factual"].astype(float)
        pred = np.load(OLD / f"logits_{name}.npz")["factual"].astype(float).sum(-1)
        act = f[:, :, :, 2]
        p = odds(pred)
        s[name] = p
        s[name + "_motor"] = odds(2 * act)
        comparisons.append((name + "_motor", name))
        for weight, mode in [(1 / 16, "small"), (1 / 4, "medium"), (1, "equal")]:
            tag = name + "_" + mode
            mixed = (pred + 2 * weight * act) / (1 + weight)
            s[tag] = odds(mixed)
            s[tag + "_positions"] = keep_shape(s[tag], pred)
            s[tag + "_shape"] = keep_shape(p, mixed)
            comparisons.extend(
                [(tag, tag + "_positions"), (tag + "_positions", name), (tag + "_shape", name)]
            )

        def corr(a, b):
            a = a - a.mean(2, keepdims=True)
            b = b - b.mean(2, keepdims=True)
            return ((a * b).sum(2) / np.sqrt((a * a).sum(2) * (b * b).sum(2)).clip(min=1e-15)).mean(0)

        targ = dict(
            motor_fit=corr(act, motor[None]),
            other_fit=corr(act, judge[None]),
            motor_pay=corr(act, pay[None]),
            info_pay=corr(pred, pay[None]),
            predictive=corr(pred, joint[None]),
        )
        diagnostics[name] = dict(
            zip(targ, grouped(ordinary & demo, np.column_stack(list(targ.values()))).tolist())
        )
    write("regression", diagnostics)
    out = effects(s, comparisons, "positions")
    for k, v in out.items():
        if k.startswith("integrated"):
            print(
                k,
                " ".join(
                    ("%+.6f" % v[f]["delta"][0]) + ("*" if v[f]["delta"][1] * v[f]["delta"][2] > 0 else "")
                    for f in [
                        "expert",
                        "judge",
                        "pay",
                        "pay_demo",
                        "pay_random",
                        "changed",
                        "death",
                        "zombie",
                    ]
                ),
            )


if __name__ == "__main__":
    run()
