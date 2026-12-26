"""Print current training and release progress from actual durable files. No device access."""

import json, numpy as np, datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUN = HERE.parents[1] / "saccade_ap1_shared_craftax" / "p1_world1"


def read(f):
    rows = []
    if f.exists():
        for ln in f.read_text().splitlines():
            try:
                rows.append(json.loads(ln))
            except json.JSONDecodeError:
                break
    return rows


def main():
    allrows = read(RUN / "log.jsonl")
    train = [r for r in allrows if "steps" in r]
    releases = [r for r in allrows if "eye_release_seconds" in r]
    saved = [r for r in allrows if "monitor" in r]
    eye = read(RUN / "predictive_gaze.jsonl")
    decisions = [r for r in eye if "status" in r]
    if not train:
        print("no completed update yet")
        return
    last = train[-1]
    update = last["update"]
    f = last["frames"]
    checkpoints = {r["update"] for r in saved}
    print(
        "update",
        update,
        "of 15625; frames",
        f,
        round(100 * f / 25600000, 2),
        "percent; latest write UTC",
        datetime.datetime.fromtimestamp((RUN / "log.jsonl").stat().st_mtime, datetime.timezone.utc).strftime(
            "%m-%d %H:%M:%S"
        ),
    )
    print(
        "step",
        last["steps"],
        "peak GiB",
        round(last["peak_gib"], 3),
        "loss",
        round(last["g1"], 7),
        "norm",
        round(last["grad_norm"], 5),
    )
    if eye:
        obj = next((r for r in reversed(eye) if "learned_fraction" in r), {})
        print(
            "looks",
            obj.get("learned_fraction"),
            "labels",
            obj.get("labels"),
            "candidate",
            obj.get("version"),
            "served",
            obj.get("served_version"),
        )
    print("published decisions", [(v["version"], v["status"]) for v in decisions])
    print("checkpoints", [(r["checkpoint"], round(r["monitor"]["g1"], 6)) for r in saved])
    speeds = []
    for lo, hi, prior in [(0, 5000, 1.48), (5000, 12500, 1.74), (12500, 15625, 8.12)]:
        v = [
            r["sec_per_update"]
            for r in train
            if max(1, lo) < r["update"] <= hi and r["update"] - 25 not in checkpoints and r["update"] != 25
        ]
        rate = float(np.mean(v)) if len(v) >= 8 else prior
        speeds.append((lo, hi, round(rate, 4), len(v), round(np.mean(v[-12:]), 4) if v else None))
    seconds = sum(max(0, b - max(a, update)) * s for a, b, s, _, _ in speeds)
    waits = [
        (r["sec_per_update"] - next(s for a, b, s, _, _ in speeds if a < r["update"] <= b)) * 25
        for r in train
        if r["update"] - 25 in checkpoints
    ]
    delay = float(np.mean(waits)) if len(waits) >= 2 else 350.0
    seconds += max(0, 10 - len(saved)) * delay
    release = [r["eye_release_seconds"] for r in releases]
    seconds += max(0, 10 - len(release)) * (float(np.mean(release)) if len(release) >= 2 else 170.0)
    eta = (RUN / "log.jsonl").stat().st_mtime + seconds
    print("phase means, sample counts, recent", speeds)
    print(
        "estimated end UTC, subject to eye and monitoring",
        datetime.datetime.fromtimestamp(eta, datetime.timezone.utc).strftime("%m-%d %H:%M"),
        "release times",
        np.round(release),
        "monitors and writes",
        np.round(waits),
    )


if __name__ == "__main__":
    main()
