"""Additional time from the final two rate checks, only if counters and stability agree."""

import json
from pathlib import Path
from budget import read, price

HERE = Path(__file__).parent


def compare():
    original = read("camera_cost")
    alternatives = {k: read("test_margin_" + k) for k in ("short", "long")}
    for k, v in alternatives.items():
        assert v["counters"]
        assert v["reuse"] == ([0, 0] if k == "short" else [3328, 3328])
        assert max(v["max_error"]) == 0, (k, v["max_error"])
        assert v["timing"][1]["peak"] < 4.65
    weight = original["forecasts"]["wide"]
    old = weight["extra_seconds"]
    stages = {k: d["updates"] for k, d in weight["parts"].items()}
    pieces = {k: weight["parts"][k]["name"] for k in ("start", "learn", "middle")}
    charged = price(pieces, "margin_short", "margin_long", stages, old)
    for n, tag in [(1, "one"), (10, "ten")]:
        extra = n * original["charges"]["one_calibration"] / 3600
        charged["plus_" + tag + "_calibration" + ("s" if n > 1 else "")] = charged["hours"] + extra
        charged[tag + "_plus_slow_5"] = charged["slower5"] + extra
    delta = weight["work_seconds"] - charged["work_seconds"]
    out = dict(base_s=weight["seconds"], saved_s=delta, projections=charged)
    print(
        "saving",
        delta,
        "with one",
        charged["plus_one_calibration"],
        "with ten",
        charged["plus_ten_calibrations"],
    )
    (HERE / "margin_cost.json").write_text(json.dumps(out, indent=1, allow_nan=False, default=float) + "\n")


if __name__ == "__main__":
    compare()
