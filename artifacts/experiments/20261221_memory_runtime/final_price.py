"""Explicit clock accounting. Separate observed traces from conditional projections."""

from price import *


def run():
    fullio = sum(v["extra"] for v in read("input_clock")["loader"].values())
    release = read("release")["seconds"] * 10 / 3600
    small = read("monitor64")["elapsed"] * 40 / 3600
    large = read("monitor_proxy")["elapsed"] * 80 / 3600
    alt = read("release_reused") if (root / "release_reused.json").exists() else None
    if alt and not alt["identical"]:
        alt = None
    used = alt["seconds"] * 10 / 3600 if alt else release
    fixed = 120 / 3600
    overhead = small + fixed + used + fullio
    result = dict(
        eye_repeated=release,
        eye=used,
        monitor=small,
        larger=large,
        extra_input=fullio,
        init=fixed,
        overhead=overhead,
    )
    source = read("fast-price")
    total = 0
    for g in ["mixed", "persistent"]:
        rows = []
        for z in source[g]:
            r = z["stages"]
            h = z["updates_h"]
            original = "fast-" + g
            s = z["seed"]
            tag = f"{g}-{s}"
            for i, k in enumerate(["shadow", "short", "long"]):
                trial = measure(f"{original}-{k}-{s}", i)
                assert trial == r[i]
                total += trial["sampled"]
            rows.append((tag, h, r))
        if g == "mixed" and (root / "run/repeat-mixed-long-41849.ok").exists():
            r = [
                measure("repeat-mixed-" + stage + "-41849", i)
                for i, stage in enumerate(["shadow", "short", "long"])
            ]
            rows.append(("repeat", sum(v["elapsed_h"] for v in r), r))
        result[g] = {}
        for tag, h, r in rows:
            exp = 2500 * (r[1]["seconds"] - r[0]["seconds"]) / 3600
            record = dict(
                train=h,
                seconds=[v["seconds"] for v in r],
                raw_meter=[v["candidates"] for v in r],
                peak=max(v["peak"] for v in r),
                gaze_table_peak_delta=max(v["max_table_delta"] for v in r),
                ordinary=h + overhead,
                unshared_release=h + overhead + release - used,
                more_monitor=h + overhead + large - small,
                early_promotion=h + overhead + exp,
                margin_mins=(14 - h - overhead) * 60,
            )
            result[g][tag] = record
            print(
                tag,
                *[
                    round(record[k], 4)
                    for k in [
                        "train",
                        "ordinary",
                        "unshared_release",
                        "more_monitor",
                        "early_promotion",
                        "peak",
                    ]
                ],
            )
    result["sample_count_primary"] = total
    (root / "clock.json").write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    run()
