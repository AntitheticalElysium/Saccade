"""Full exposure ledger. No extrapolation by steps of simulated time.
Use only durations from this checkout's card for the learner and monitors.
"""

from pathlib import Path
import json
import numpy as np
import sys

HERE = Path(__file__).parent.resolve()


def read(label):
    return json.loads((HERE / (label + ".json")).read_text())


def update_cost(label):
    h = read(label)
    n = h["length"]
    samples = h["times"][h["warm"] :]
    length = 16 * n
    t = np.array([x["seconds"] for x in samples])
    assert np.isclose(t.mean(), h["mean"]) and len(t) == h["n"] - h["warm"]
    assert h["times"][-1]["rows"] == length * h["n"]
    assert h["times"][-1]["labels"] == (0 if h["stage"] == "start" else h["n"] * length // 4096 * 16)
    logs = h["hardware"]
    rates = {
        key: np.quantile([float(v[key]) for v in logs if key in v], (0.1, 0.5, 0.9)).tolist()
        for key in ("power.draw", "temperature.gpu", "clocks.sm")
    }
    gc = [v["collect"] for v in samples if "collect" in v]
    return dict(
        name=label,
        frames=length,
        mean=t.mean(),
        samples=len(t),
        peak=h["peak"],
        median=np.median(t),
        scatter=t.std(),
        rates=rates,
        gc=np.mean(gc) if gc else None,
    )


def price(phases, short, long, stages, extra):
    parts = {key: update_cost(v) for key, v in {**phases, "short": short, "long": long}.items()}
    assert set(parts) == set(stages)
    assert sum(stages[k] * d["frames"] for k, d in parts.items()) == 25600000
    gc = max(x["gc"] for x in parts.values() if x["gc"] is not None)
    for k, d in parts.items():
        d["updates"] = stages[k]
        d["subtotal"] = stages[k] * (d["mean"] + (d["gc"] if d["gc"] is not None else gc))
    work = sum(d["subtotal"] for d in parts.values())
    total = work + extra
    return dict(
        parts=parts,
        work_seconds=work,
        extra_seconds=extra,
        seconds=total,
        hours=total / 3600,
        slack_s=46800 - total,
        critical_slowdown=(46800 - total) / work,
        slower5=(work * 1.05 + extra) / 3600,
        slower10=(work * 1.1 + extra) / 3600,
    )


def result(flavor="rapid", label="trial", prefix="holdout", path="camera_cost"):
    stages = dict(start=768, learn=1732, middle=2500, short=7500, long=3125)
    phases = {k: label + "_" + k for k in ("start", "learn", "middle")}
    bootstrap = read(label + "_bootstrap")
    assert bootstrap["times"][151]["labels"] == 608 and bootstrap["times"][151]["head_updates"] >= 700
    assert bootstrap["times"][151]["rows"] == 152 * 1024
    cold_overhead = max(
        0.0, sum(r["seconds"] for r in bootstrap["times"][:152]) - 152 * read(phases["learn"])["mean"]
    )
    camera = read("monitor_scaled" if (HERE / "monitor_scaled.json").exists() else "camera_monitor")
    serving = read("camera_release")
    assert camera["episodes"] == serving["episodes"] == 48 and camera["windows"] == 2000
    assert serving["result"]["census"]["kept"] == 720
    parent = json.loads((HERE.parent / "20261228_maze_clock/time_budget.json").read_text())["pricing"]
    # Existing diagnostic, loading and save estimates come from an actual 160-step run.
    # Add measured private camera save, without discount for any overlap.
    restart = read("stable_recovery_" + flavor)
    assert (
        all(restart["load"].values()) and all(restart["trace"].values()) and all(restart["endpoint"].values())
    )
    expenses = dict(
        grade=camera["seconds"],
        release=serving["seconds"],
        other_checkpoint=parent["per"],
        extra_camera_checkpoint=restart["whole"]["serialized_s"],
        startup=parent["startup"],
        cold_49=cold_overhead,
    )
    extra = (
        10 * (camera["seconds"] + serving["seconds"] + parent["per"] + restart["whole"]["serialized_s"])
        + parent["startup"]
        + cold_overhead
    )
    price_file = HERE / "fit_cost.json"
    assert price_file.exists(), (
        "Measure the cost of a separate stationary fit before estimating the camera run."
    )
    rate = json.loads(price_file.read_text())["seconds"]
    expenses["one_calibration"] = rate
    book = dict(charges=expenses, forecasts={})
    assert flavor == "rapid"
    # The original attempted cache is an observed pass through the
    # unmodified projections. Leave its trial name (and no-op) visible.
    assert read("rated256_retained_counts") == dict(fresh=0, repeated=0)
    for name, pair in [
        ("earlier_before_ordering", ("rated64_retained", "rated256_retained")),
        ("screen", ("rated64_rapid", "rated256_rapid")),
        ("other", (prefix + "_short", prefix + "_long")),
        ("wide", ("wide_short", "wide_long")),
    ]:
        bill = price(phases, *pair, stages, extra)
        bill["plus_one_calibration"] = (bill["seconds"] + rate) / 3600
        bill["plus_ten_calibrations"] = (bill["seconds"] + 10 * rate) / 3600
        bill["one_plus_slow_5"] = bill["slower5"] + rate / 3600
        bill["ten_plus_slow_5"] = bill["slower5"] + 10 * rate / 3600
        book["forecasts"][name] = bill
        print(name, bill["hours"], bill["critical_slowdown"], bill["slower5"], bill["slack_s"])
    print(expenses)
    (HERE / (path + ".json")).write_text(json.dumps(book, indent=1, allow_nan=False, default=float) + "\n")


if __name__ == "__main__":
    result(*sys.argv[1:])
