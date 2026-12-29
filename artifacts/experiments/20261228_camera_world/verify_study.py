"""Independent arithmetic and cross-file checks on tracked evidence. CPU and standard library only."""

import json
from pathlib import Path
import math
import sys

HERE = Path(__file__).parent
OPTICS = HERE.parent / "20261228_sensed_place"
TIMING = HERE.parent / "20261228_maze_clock"


def read(name, where=HERE):
    return json.loads((where / (name + ".json")).read_text())


def close(a, b, eps=1.0e-7):
    assert math.isclose(a, b, abs_tol=eps, rel_tol=eps), (a, b)


def duration():
    q = read("camera_cost")
    price = read("margin_cost")
    base = price["projections"]
    schedule = dict(start=(768, 64), learn=(1732, 64), middle=(2500, 64), short=(7500, 64), long=(3125, 256))
    assert sum(n * t * 16 for n, t in schedule.values()) == 25600000
    for row in (*q["forecasts"].values(), base):
        charges = 0.0
        for group, (n, t) in schedule.items():
            item = row["parts"][group]
            record = read(item["name"])
            x = record["times"][record["warm"] :]
            if any("collect" not in s for s in x):
                assert item["name"].endswith("_retained")  # initial instrumented baseline
                charges += item["subtotal"]
                continue
            assert record["length"] == t and item["updates"] == n
            assert record["times"][-1]["rows"] == 16 * record["n"] * t
            measured = n * sum(s["seconds"] + s["collect"] for s in x) / len(x)
            close(measured, item["subtotal"])
            charges += measured
        close(charges, row["work_seconds"])
    for key in ["short", "long"]:
        side = read("test_margin_" + key)
        assert side["counters"] and not any(side["max_error"])
        assert side["reuse"] == ([0, 0] if key == "short" else [3328, 3328])
    e = q["charges"]
    close(e["grade"], read("monitor_scaled")["seconds"])
    close(e["release"], read("camera_release")["seconds"])
    close(e["one_calibration"], read("fit_cost")["seconds"])
    warm = read("trial_bootstrap")["times"][151]
    assert warm["labels"] == 608 and warm["head_updates"] == 700
    other = (
        10 * (e["grade"] + e["release"] + e["other_checkpoint"] + e["extra_camera_checkpoint"])
        + e["startup"]
        + e["cold_49"]
    )
    close(base["extra_seconds"], other)
    close((other + base["work_seconds"] + e["one_calibration"]) / 3600, base["plus_one_calibration"])
    close((other + base["work_seconds"] + 10 * e["one_calibration"]) / 3600, base["plus_ten_calibrations"])
    close(q["forecasts"]["wide"]["work_seconds"] - base["work_seconds"], price["saved_s"])
    print("budget", base["plus_one_calibration"], base["plus_ten_calibrations"])


def restart():
    raw = read("recovery_rapid")
    assert all(raw["load"].values()) and not raw["endpoint"]["weights"]
    for name in ("stable", "economy"):
        r = read(name + "_recovery_rapid")
        assert r["maximum_relative"] == 0
        assert all(all(r[tag].values()) for tag in ("load", "endpoint", "logs", "trace"))
        assert r["whole"]["steps"] == r["restart"]["steps"]
        assert r["whole"]["steps"]["worlds"] == 32
    x = read("stable1-stable2")
    assert x["params"] == 396 and len(x["gradients"]) == 0 and x["trace"]
    assert all(t["repeat_new"] for t in read("terminal"))
    print("restart", "two identical steps after restoration, both schedules")


def data():
    p = read("pilot_scores")
    rpt = read("pilotcue72_scores")
    assert p["eligible"] == 2455 and rpt["eligible"] == 7489
    assert len(set(p["panel"]) & set(rpt["panel"])) == 0
    assert sorted(p["panel"] + rpt["panel"]) == list(range(96))
    for name in ("pilot", "adapt", "expected", "instrument", "lagged", "online"):
        a = read(name)
        assert a["updates"] == a["history"][-1]["index"] == 1024 and a["streams"] == 8
    for lab in ("later", "shadow", "complete"):
        a = read(lab)
        b = read("shadow")
        assert all(a["transferred"].values()) and b["rate"] == a["rate"]
        assert a["sources"]["ancestor"] == b["sources"]["ancestor"]
        assert a["history"][0]["g1"] == b["history"][0]["g1"]
        assert all(
            (t["digest"], t["rng"]) == (u["digest"], u["rng"])
            for t, u in zip(a["history"], b["history"], strict=True)
        )
    assert all(not any(row.values()) for row in read("neutral_path").values())
    for f in ("optical_check", "during_check", "support_check", "slope_check", "local_instrument"):
        a = read(f)
        assert a["privileged"] == 0 and max(a["after_reset"].values()) < 0.00002
    for f in ("private_cpu", "private_cuda"):
        if f == "private_cuda" and "early" in sys.argv:
            continue
        r = read(f)
        assert r["g1"][0] == r["g1"][1] and all(r["equality"].values()) and not any(r["predictions"].values())
        assert all(a != b for a, b in r["teacher"].values())
    for key, n in (("", 2455), ("72", 7489)):
        r = read("pilotprotectedslope" + key + "_paired")
        assert r["count"] == n
        for tag in ("clean", "intact"):
            q = r[tag]
            assert q["risk_after"] == 0 if tag == "clean" else q["over_count"]["placement"][1] > 0.0
            if "early" not in sys.argv:
                table = read("all_routes" + key)["results"][tag]
                close(table["both"]["new"][0], q["measured"][0])
                close(table["both"]["mae"][0], q["mean"][0])
                close(table["contrast"]["count"]["cell"][0], q["over_count"]["returning"][0])
                assert table["both"]["any"][0] >= q["measured"][0]
    print("diagnostics", "96 walks, 9944 eligible old surfaces, same branch exposures")


if __name__ == "__main__":
    duration()
    restart()
    data()
