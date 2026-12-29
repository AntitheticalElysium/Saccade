"""Same 25.6 million observations. Times are estimates from measured local component durations."""

from pathlib import Path
import json
import numpy as np

V = Path(__file__).parent.resolve()


def read(key):
    return json.loads((V / (key + ".json")).read_text())


def measured(stages, extra):
    total = extra
    parts = {}
    clocks = {}
    for key, n in zip(stages, (768, 1732, 2500, 7500, 3125)):
        d = read(key)
        r = d["runs"][0]
        start = d["settings"]["warm"]
        seconds = r["seconds"][start:]
        assert n > 0 and abs(np.mean(seconds) - r["mean"]) < 1.0e-6
        assert len(seconds) == d["settings"]["count"] and d["settings"]["actual"]
        required = n * r["mean"]
        parts[key] = dict(
            count=n,
            observations=n * (4096 if key.endswith("long") else 1024),
            seconds_per=r["mean"],
            subtotal=required,
            samples=len(seconds),
            peak=r["peak"],
        )
        total += required
        clocks[key] = {
            k: np.quantile([float(row[k]) for row in r["telemetry"] if k in row], [0.1, 0.5, 0.9]).tolist()
            for k in ["temperature.gpu", "clocks.sm", "power.draw"]
        }
    assert sum(x["observations"] for x in parts.values()) == 25600000
    return dict(
        parts=parts,
        training_sec=total - extra,
        other_sec=extra,
        hours=total / 3600,
        plus5=(1.05 * (total - extra) + extra) / 3600,
        headroom_sec=46800 - total,
        clocks=clocks,
    )


def run():
    trials = [read("trajectory_" + k) for k in ("reference", "opt")]
    ref, fast = trials
    assert ref["start"] == fast["start"] and ref["tape"] == fast["tape"]
    normal = read("monitor_full")["rows"][0]["seconds"]
    full = read("eye_full")["rows"]
    assert full[1]["changed"] == 0 and full[1]["numeric_gap"] == 0.0
    timing = fast["clock"]
    per = sum(x["seconds"] for x in timing[1:] if x["operation"] in ["diagnostics", "write"])
    monitor = max(normal, next(x["seconds"] for x in timing if x["operation"] == "monitor"))
    once = max(
        0.0,
        fast["total"]
        - sum(x["seconds"] for x in timing[1:] if x["operation"] != "diagnostics")
        - sum(fast["times"]),
    )
    # Charge the extra 49-choice cold teaching cost, giving no credit for
    # the cheaper first steps. Runtime includes the initial serialization.
    cold = max(0.0, sum(fast["times"][:152]) - 152 * read("final_learn")["runs"][0]["mean"])
    checks = (monitor + per + full[-1]["seconds"]) * 10
    startup = once + cold
    extra = checks + startup
    budget = {}
    for group, t in (("screen", "stage"), ("holdout", "holdout")):
        budget[group] = measured(
            ["final_start", "final_learn", "final_middle", t + "_short", t + "_long"], extra
        )
    detail = dict(
        monitor=monitor, per=per, one_release=full[-1]["seconds"], startup=once, cold=cold, extra=extra
    )
    keys = (
        "g1",
        "cont",
        "cont_forecast",
        "rec",
        "movement",
        "distance",
        "tsp",
        "reward",
        "reward_forecast",
        "grad_norm",
    )
    compared = dict(
        monitor=fast["check"]["monitor"]["g1"] / ref["check"]["monitor"]["g1"] - 1,
        trailing={k: fast["end"][k] / ref["end"][k] - 1 for k in keys},
        changes=fast["final"] != ref["final"],
    )
    result = dict(pricing=detail, forecasts=budget, relative=compared)
    (V / "time_budget.json").write_text(json.dumps(result, indent=1, allow_nan=False) + "\n")
    print(detail)
    for k, v in budget.items():
        print(k, v["hours"], v["plus5"], v["headroom_sec"])
    print(compared)


if __name__ == "__main__":
    run()
