"""Portable, CPU-only arithmetic checks on committed receipts. Does not load a saved model."""

import json, math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(name, folder=HERE):
    return json.loads((folder / (name + ".json")).read_text())


def verify():
    boundary = read("boundary")
    key = boundary["sources"]
    assert read("standard_start")["digest"] == key
    assert boundary["initialized_without_external_cache"]
    assert boundary["dev_identifier_order"] == 96
    for n in ["64", "256"]:
        row = read("chronological")[n]
        assert row["previous"]["events"] and row["now"]["future_effect"] > 0
        assert sum(v for k, v in row["now"].items() if k != "future_effect") == 0
    small = read("final_held")
    large = read("final_direct")
    assert all(small["matched"].values()) and len(small["matched"]) >= 16
    for record, count in [(small, 32), (large, 720)]:
        assert record["digest"] == key
        rows = record["ledgers"]["training"]
        assert [q["steps"] for q in rows] == [64] * 16 + [256] * 4
        assert sum(q["retained_projections"][1] for q in rows) == 256
        assert rows[-1]["frames"] == 32768
        assert all(k["readings"]["census"]["kept"] == count for k in record["gate"])
        assert len(record["gate"]) == 2
    for pair in large["ledgers"]["checks"]:
        assert pair["monitor"]["windows"] == 2000
        assert len(pair["monitor"]["corpora"]["artifacts/maze_v2"]["levels"]) == 8
    arm = read("priced")
    cost = read("margin_cost", HERE.parent / "20261228_camera_world")["projections"]
    price = read("camera_cost", HERE.parent / "20261228_camera_world")["charges"]
    work = sum(cost["parts"][x]["subtotal"] for x in ("start", "learn", "middle"))
    for k, n in [("short", 7500), ("long", 3125)]:
        obs = read("final_price_" + k)
        assert obs["owner"] == key
        assert obs["reuse"] == ([0, 0] if k == "short" else [1792, 1792])
        data = obs["times"][obs["warm"] :]
        t = sum(q["seconds"] + q["collect"] for q in data) / len(data)
        assert math.isclose(t, arm["schedule"][k]["mean"], abs_tol=1e-9)
        work += n * t
    fixed = cost["extra_seconds"] + price["one_calibration"]
    assert math.isclose(work + fixed, arm["seconds"], abs_tol=1e-6)
    expensive = max(arm["hours"], arm["prior"])
    print("Consistent source", key)
    print("Selected forecast (hours)", expensive, "margin in minutes", (13 - expensive) * 60)


if __name__ == "__main__":
    verify()
