"""Stress the time margin with slow contiguous quarters. This is not a forecast interval."""

from pathlib import Path
import json, statistics, math

HERE = Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE / (name + ".json")).read_text())


def compute():
    forecast = read("margin_cost")["projections"]
    baseline = forecast["plus_one_calibration"] * 3600
    total = forecast["work_seconds"]
    fixed = baseline - total
    table = {}
    for k, item in forecast["parts"].items():
        record = read(item["name"])
        data = [d["seconds"] + d["collect"] for d in record["times"][record["warm"] :]]
        width = len(data) // 4
        assert 4 * width == len(data)
        quarters = [statistics.mean(data[a : a + width]) for a in range(0, len(data), width)]
        duration = statistics.mean(data)
        assert math.isclose(duration * item["updates"], item["subtotal"], abs_tol=1e-5)
        table[k] = dict(
            quarters=quarters,
            block=width,
            max=max(quarters),
            mean=duration,
            limit=duration + (46800 - baseline) / item["updates"],
            updates=item["updates"],
        )

    def exposure(slow):
        return fixed + sum(
            values["updates"] * values["max" if k in slow else "mean"] for k, values in table.items()
        )

    out = dict(
        rates=table,
        mean=exposure(()),
        slow_late=exposure(["short", "long"]),
        all_slow=exposure(table),
        common_margin=(46800 - baseline) / total,
    )
    print(out)
    (HERE / "exposure.json").write_text(json.dumps(out, indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    compute()
