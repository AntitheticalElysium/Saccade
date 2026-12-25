"""Historical release schedule applied to separate, complete measured runs."""

from pathlib import Path
import numpy as np, json

root = Path(__file__).resolve().parent


def read(f):
    return json.loads((root / (f + ".json")).read_text())


def measure(q, idx):
    r = read(q)
    a = r["history"]
    assert len(a) == r["params"]["n"] and (root / "run" / (q + ".ok")).is_file()
    stage = read("schedule")["stages"][idx]
    eligible = a[1:]
    rate = stage["teach"] / stage["count"]
    y = np.array([x["total"] for x in eligible])
    z = np.array([x["labels"] > 0 for x in eligible])
    assert all(x["labels"] in (0, 16) for x in a)
    assert z.any()
    if rate < 1:
        assert (~z).any()
        cost = (1 - rate) * y[~z].mean() + rate * y[z].mean()
    else:
        assert z.all()
        cost = y.mean()
    return dict(
        mean=y.mean(),
        seconds=cost,
        median=np.median(y),
        teacher_share=rate,
        elapsed_h=cost * stage["count"] / 3600,
        candidates=float(np.mean([s["candidates"] for s in a])),
        peak=max(s["peak"] for s in a),
        warm=len(y),
        sampled=len(a) * r["params"]["l"] * 16,
        expose=[a[0]["total"], a[-1]["total"]],
        cold_s=max(0, a[0]["total"] - cost),
        max_table_delta=max(s.get("roll_table_rel", 0) for s in a),
    )


def run(prefix=""):
    monitoring = read("input_clock")["typical_extra"]
    release = read("actual")["release_hours"]
    fullio = sum(v["extra"] for v in read("input_clock")["loader"].values())
    proxy = read("monitor_proxy")["elapsed"] * 80 / 3600 if (root / "monitor_proxy.json").exists() else None
    budget = max(monitoring, proxy or 0)
    res = dict(
        release_h=release, historical_monitor_h=monitoring, input_extra_h=fullio, monitor_proxy_h=proxy
    )
    for group in ("mixed", "persistent"):
        arms = []
        for seed in (41849, 781206):
            if not (root / f"run/{prefix}{group}-long-{seed}.ok").exists():
                continue
            costs = [
                measure(f"{prefix}{group}-{tag}-{seed}", i)
                for i, tag in enumerate(("shadow", "short", "long"))
            ]
            hours = sum(c["elapsed_h"] for c in costs)
            # All overhead is disclosed. S0 input clock is added in full for both mixtures as a conservative sensitivity.
            direct = hours + release
            allowance = direct + budget + fullio + 120 / 3600
            faster = allowance + 2500 * (costs[1]["seconds"] - costs[0]["seconds"]) / 3600
            arms.append(
                dict(
                    seed=seed,
                    stages=costs,
                    updates_h=hours,
                    updates_release_h=direct,
                    with_allowance=allowance,
                    earlier_active_bound=faster,
                    budget_for_remaining_minutes=(14 - direct) * 60,
                )
            )
            print(
                group,
                seed,
                np.round([c["seconds"] for c in costs], 4),
                *[round(v, 4) for v in (hours, direct, allowance, faster)],
            )
        res[group] = arms
    (root / (prefix + "price.json")).write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    run()
    run("fast-")
