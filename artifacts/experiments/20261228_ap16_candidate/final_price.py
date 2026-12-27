"""Stress price under the new disturbance draw. Does not run a policy-training job."""

from pathlib import Path
from unittest.mock import patch
import sys, json, math
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import entry
from entry import arm, causal
import stages
from runtime import variants


def benchmark(tag):
    assert tag in ("long", "short")
    m = arm.margin.Periodic()
    E = arm.E
    L = arm.L
    ctx = arm.stable
    n = "final_price_" + tag
    series = (256, 28, 4, "retained") if tag == "long" else (64, 40, 8, "rapid")
    dest = HERE / (n + ".json")
    assert not dest.exists()
    plan = arm.recipe()
    power = plan["camera"]["strength"]
    meter = variants.replacement(
        E.run, [('(HERE / (name + ".json")).write_text(', "destination.write_text(")], destination=dest
    )
    seen = [0, 0]
    source = E.keep.Down.forward

    def count(c, x, w, slot):
        seen[int(bool(slot))] += 1
        return source(c, x, w, slot)

    with (
        ctx.use(),
        L.use("frozen"),
        patch.object(arm.scale.Scalar, "mode", "off"),
        patch.object(E, "init", stages.other(8128)),
        patch.object(E.keep.Down, "forward", staticmethod(count)),
    ):
        # Replacement functions bind their own globals. Bind the operative
        # instruction here, rather than patching an unrelated module copy.
        def instrument(raw, dev, noise, seed):
            tape, ref = causal.instrument(raw, dev, power, seed)
            tape["felt"][:, :8, :3] = arm.M.SP.motion(bookkeeper[0].ring).detach().cpu().numpy()
            return tape, ref

        bookkeeper = []
        step = E.chronology_step

        def wrapper(m, book, *a, **kw):
            bookkeeper[:] = [book["h"]]
            return step(m, book, *a, **kw)

        money = meter.__globals__
        money["gc"] = m
        money["init"] = E.init
        money["Live"] = E.Live
        money["chronology_step"] = wrapper
        with patch.object(arm.S, "instrument", instrument):
            meter(n, *series, "full")
    assert seen == ([1792, 1792] if tag == "long" else [0, 0])
    report = json.loads(dest.read_text())
    report.update(reuse=seen, collections=m.tick, owner=entry.proposal()["identity"], strength=power)
    assert m.tick == math.ceil(series[1] / 8)
    assert report["times"][-1]["rows"] == 16 * series[0] * series[1]
    assert report["times"][-1]["labels"] == 16 * (16 * series[0] * series[1] // 4096)
    dest.write_text(json.dumps(report, indent=1, allow_nan=False) + "\n")
    print("cache", seen, "collection", m.tick, "max", report["peak"])


def ledger():
    load = lambda p: json.loads(p.read_text())
    original = load(arm.W / "margin_cost.json")["projections"]
    spending = load(arm.W / "camera_cost.json")["charges"]
    actual = {}
    for k in ("long", "short"):
        a = load(HERE / ("final_price_" + k + ".json"))
        s = a["times"][a["warm"] :]
        cost = [v["seconds"] + v["collect"] for v in s]
        assert len(s) == (32 if k == "short" else 24)
        assert a["reuse"][1] == (1792 if k == "long" else 0)
        assert a["owner"] == entry.proposal()["identity"]
        actual[k] = dict(
            peak=a["peak"],
            mean=float(np.mean(cost)),
            quarters=list(map(float, [np.mean(z) for z in np.split(np.array(cost), 4)])),
            retained=list(map(float, [z["held"] for z in s])),
            updates=original["parts"][k]["updates"],
            samples=len(s),
        )
    fixed = original["extra_seconds"] + spending["one_calibration"]
    early = sum(original["parts"][k]["subtotal"] for k in ("start", "learn", "middle"))
    total = early + sum(x["mean"] * x["updates"] for x in actual.values())
    report = dict(
        schedule=actual,
        initial=early,
        fixed=fixed,
        updates=total,
        seconds=total + fixed,
        hours=(total + fixed) / 3600,
        slow5=(total * 1.05 + fixed) / 3600,
        prior=original["plus_one_calibration"],
        max_long=(46800 - fixed - early - actual["short"]["mean"] * 7500) / 3125,
    )
    print("estimates", report["hours"], report["prior"], "slow", report["slow5"])
    (HERE / "priced.json").write_text(json.dumps(report, indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    if sys.argv[1] == "report":
        ledger()
    else:
        benchmark(sys.argv[1])
