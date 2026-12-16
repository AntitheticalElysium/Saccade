"""Cross evaluation and a purely geometric bound on opportunities for distal choices."""

from .core import np, torch, write, log, restore, save, measure, RUN, cat
from .dataset import branch, dataset
from .sweep import predict, rebuild, SEEDS
from .grades import metrics


def coverage(tag, z):
    files = cat([dict(np.load(q)) for q in sorted(RUN.glob("engine_dev" + tag + "_????.npz"))])
    np.testing.assert_array_equal(files["id"], np.arange(len(z["plans"])))
    move = files["delta"].astype(np.int16)
    alive = (files["end"].cumsum(-1) - files["end"]) == 0
    pos = move.cumsum(axis=3) - move
    geo = restore("camera")
    bound = abs(geo["offset"]).max(0)
    reached = (abs(pos) >= bound).any(-1) & alive
    left = (abs(pos) > bound).any(-1) & alive
    # These are artificial upper bounds for direct contacts, not for forecasting distant events or avoiding a wall.
    plan = z["plans"].numpy()
    step = np.array([[0, 0], [0, -1], [0, 1], [-1, 0], [1, 0]])
    last = np.zeros((*plan.shape[:2], 2), int)
    targets = []
    for a in plan.transpose(2, 0, 1):
        go = (a > 0) & (a <= 4)
        last[go] = step[a[go]]
        targets.append(last.copy())
    aim = np.stack(targets, axis=2)[:, :, None]
    interacts = (plan[:, :, None] == 5) & aim.any(-1) & alive
    remote = (abs(pos + aim) > bound).any(-1) & interacts
    crossed = move.any(4) & alive
    far = remote.any(-1).mean(2)
    e = z["rows"][:, 0].numpy()
    table = dict(
        moves=measure(e, crossed.sum(-1).mean((1, 2))),
        any_opportunity=measure(e, reached.any(-1).any(1).mean(1)),
        per_option=measure(e, reached.any(-1).mean((1, 2))),
        per_slot=measure(e, reached.mean((1, 2, 3))),
        walks_outside=measure(e, left.any(-1).mean((1, 2))),
        interaction_anywhere=measure(e, (plan == 5).any(2).mean(1)),
        interaction_seen_orientation=measure(e, interacts.any(-1).mean((1, 2))),
        interaction_remote=measure(e, far.mean(1)),
        any_remote=measure(e, remote.any(-1).any(1).mean(1)),
        many_remote=measure(e, (remote.any(-1).sum(1) > 1).mean(1)),
        final_interaction=measure(e, (plan[:, :, -1] == 5).mean(1)),
        noninitial_interaction=measure(e, (plan[:, :, 1:] == 5).any(2).mean(1)),
    )
    return table, far, reached.any(-1).mean(2)


@torch.no_grad()
def main():
    d = dataset("dev")
    results = {}
    for target in ["p", "5", "q", "7"]:
        z = branch("dev", target)
        stats, fraction, opportunity = coverage(target, z)
        y = {k: v.numpy() for k, v in z.items()}
        e = y["rows"][:, 0]
        plans = y["plans"]
        pay = y["total"]
        report = dict(exposure=stats)
        samples = dict(ep=e, distal=fraction, possible=opportunity, truth=pay)
        for teach in ["old", "p"]:
            aligned = target in (["p", "q"] if teach == "p" else ["5", "7"])
            names = ["sight:forecast" if teach == "old" else "sight:forecast_detach", "store:forecast_detach"]

            def get(name):
                if aligned:
                    return restore(f"pred_{teach}_{target}_{name}")["full"]
                tmp = []
                for seed in SEEDS:
                    net = rebuild(name, seed, teach, "cpu")
                    tmp.append(predict(net, d, z, bs=96)[0].numpy())
                return np.stack(tmp)

            base, score = map(get, names)
            samples[teach + "_sight"] = base
            samples[teach + "_store"] = score
            mem = metrics(score, y)["value"].mean(0)
            control = metrics(base, y)["value"].mean(0)
            remote = fraction.max(1) >= 0.5
            can = opportunity.max(1) >= 0.5
            selected = plans[np.arange(len(e)), score.argmax(2), 0]
            standard = plans[np.arange(len(e)), base.argmax(2), 0]
            detail = dict(
                overall=measure(e, mem, y=control),
                could_reach=measure(e, mem, can, control),
                short=measure(e, mem, ~can, control),
                distal=measure(e, mem, remote, control),
                ordinary=measure(e, mem, ~remote, control),
                first=measure(e, (selected != standard).mean(0)),
                changed=measure(e, (score.argmax(2) != base.argmax(2)).mean(0)),
                early_gap=measure(e, (pay.max(1) - control), ~can),
                late_gap=measure(e, (pay.max(1) - control), can),
            )
            report[teach] = detail
            log(target, teach, detail["overall"])
        results[target] = report
        save("reach_" + target, **samples)
        write("reach", results)


if __name__ == "__main__":
    main()
