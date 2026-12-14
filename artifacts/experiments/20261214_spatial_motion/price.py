"""AP1 time projection combining measured early, late and checkpoint work for a fixed release scenario."""

from .stats import ROOT, SEEDS, dump
import json, numpy as np


def get(p):
    return json.loads((ROOT / p).read_text())


def main():
    d = get("cost.json")
    out = {}
    for arm in ("plain", "spatial"):
        base = "native" if arm == "plain" else "spatial"
        one = get(f"73034_early_{arm}/early.json")
        diagnostic = get(f"73034_early_{arm}/diagnostics.json")["seconds"]
        active = d["warmed"]["timed_" + arm]
        times = [get(f"{seed}_{base}/monitor.json") for seed in SEEDS]
        mean = lambda k: float(np.mean([v[k] for v in times]))
        # Main estimate uses the mean of BOTH full checkpoint trials. One warm outlier at short step 8
        # exists in all three cuts of the second seed. Also quote the sensitivity to a longer warm-up.
        early = {
            "unlabelled": 768 * one["before"],
            "first_fit": one["bootstrap_total"],
            "shadow": (2500 - 920) * one["shadow"],
            "learned_pre_shortcut": (5000 - 2500) * one["active_before_shortcuts"],
            "startup": one["startup"] + one["actor_start_s"],
        }
        fixed = {
            "eye_releases": 10 * mean("release_s"),
            "monitor": 10 * mean("monitor_s"),
            "saves": 10 * mean("save_pair_s"),
            "encoder_diagnostics": 10 * diagnostic,
        }
        late = {"learned_64": 7500 * active["64"], "learned_256": 3125 * active["256"]}
        sources = {}
        for seed in SEEDS:
            rows = [json.loads(x) for x in (ROOT / f"{seed}_timed_{arm}/log.jsonl").read_text().splitlines()]
            warm8 = float(np.mean([r["sec_per_update"] for r in rows[8:28]]))
            sources[seed] = {
                "short_warm8": warm8,
                "warm8_hours": (
                    warm8 * 7500
                    + 3125 * d["cost"][f"{seed}_timed_{arm}"]["256"]["seconds"]
                    + sum(early.values())
                    + sum(fixed.values())
                )
                / 3600,
            }
        seconds = {**early, **fixed, **late}
        out[arm] = dict(
            seconds=seconds,
            total_hours=sum(seconds.values()) / 3600,
            skip_first_eight_hours=float(np.mean([s["warm8_hours"] for s in sources.values()])),
            checkpoint_minutes=sum(fixed.values()) / 60,
            active_full_hours=(sum(fixed.values()) + active["startup_s"]) / 3600 + active["hours"],
            sources=sources,
        )
    for component in ("total_hours", "skip_first_eight_hours", "active_full_hours"):
        a, b = out["spatial"][component], out["plain"][component]
        out[component] = {"minutes": (a - b) * 60, "overhead_percent": 100 * (a / b - 1)}
    print(json.dumps(out, indent=1))
    dump(ROOT / "price.json", out)


if __name__ == "__main__":
    main()
