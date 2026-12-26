"""Audit the real training exposure, release timings and first-order meeting proxy without reading recovery checkpoints."""

import json
from pathlib import Path
import numpy as np
from paired import D, dump

root = D.parents[2] / "artifacts"


def directory(w, today):
    key = ("ap15" if w == "craftax" else "ap1_maze") if today else f"asking_{w}"
    return root / f"saccade_{key}/p1_world1"


def records(p):
    with p.open("rb") as f:
        for r in f:
            if r.endswith(b"\n"):
                yield json.loads(r)


def measure(path, until):
    history = list(records(path / "log.jsonl"))
    log = [r for r in history if "g1" in r and r["update"] <= until]
    eye = list(records(path / "predictive_gaze.jsonl"))
    monitor = {r["update"]: r["monitor"]["g1"] for r in history if "monitor" in r and r["update"] <= until}
    served = [
        {k: r[k] for k in ("release_frames", "status", "version", "served_version")}
        for r in eye
        if "release_frames" in r and r["release_frames"] <= until * 1024
    ]
    keys = [
        "g1",
        "movement",
        "tsp",
        "rec",
        "reward",
        "reward_forecast_1",
        "reward_forecast",
        "cont",
        "cont_forecast",
        "distance",
        "grad_norm",
        "sigma",
        "peak_gib",
        "sec_per_update",
        "motor",
        "motor_right",
        "motor_tokens_apart",
    ]
    times = [(1, 1), (2, 2500), (2501, 5000), (2001, 2500), (4501, 5000)]
    blocks = {}
    for lo, hi in times:
        group = [r for r in log if lo <= r["update"] <= hi]
        if not group:
            continue
        a = {key: np.median([r[key] for r in group], axis=0) for key in keys if key in group[0]}
        a["n"] = len(group)
        a["motor_lessons"] = sum(r.get("motor_lessons", 0) for r in group)
        blocks[f"{lo}-{hi}"] = a
    return dict(monitor=monitor, served=served, blocks=blocks), log


def key_meet(log):
    keys = list(log[0]["key_met"])
    names = ("world", "belief", "motor")
    x = np.array([[r["key_met"][k] for k in keys] for r in log])
    assert np.allclose(x, x.swapaxes(-2, -1))
    when = np.array([r["update"] for r in log])
    groups = {}
    for group, mask in [
        ("all", when > 0),
        ("initial", when <= 2500),
        ("late", when > 2500),
        ("last500", when > 4500),
    ]:
        z = x[mask]
        if len(z) < 8:
            continue
        ps = {}
        for k, data in [("all", z.sum(1)), *zip(keys, z.transpose(1, 0, 2, 3))]:
            g = np.array([data[i : i + 8].sum(0) for i in range(0, len(data), 8)])
            draws = np.random.default_rng(0).integers(len(g), size=(4000, len(g)))
            rep = g[draws].sum(1)
            met = data.sum(0)
            part = ps[k] = {}
            for n, label in enumerate(names):
                row = part[label] = {
                    "diagonal": met[n, n],
                    "negative_share_draws": (rep[:, n, n] <= 0).mean(),
                    "root": np.sqrt(max(met[n, n], 0)),
                }
                pos = rep[:, n, n] > 0
                for j, other in enumerate(names):
                    if j == n or met[n, n] <= 0:
                        continue
                    num = -100 * met[n, j] / met[n, n]
                    row[other] = [num, *np.percentile(-100 * rep[pos, n, j] / rep[pos, n, n], [2.5, 97.5])]
        groups[group] = ps
    return groups


def schedule(w):
    a, b = [directory(w, t) for t in (False, True)]
    limit = min(5000, max(r["update"] for r in records(a / "log.jsonl")))
    data, log = measure(a, limit)
    base, old = measure(b, limit)
    assert [(y["update"], y["frames"], y["steps"]) for y in log] == [
        (y["update"], y["frames"], y["steps"]) for y in old
    ]
    k0 = log[0]
    keys = [k for k in k0 if k in old[0] and k not in ("sec_per_update", "peak_gib", "grad_norm")]
    n = sum(r["motor_lessons"] for r in log)
    print(w, limit, "frames", log[-1]["frames"], "motor", n)
    diffs = {k: [k0[k], old[0][k]] for k in keys if k0[k] != old[0][k]}
    t = np.dtype([("episode", "<i8"), ("time", "<i4"), ("window", "u1"), ("probability", "<f4")])
    length = limit * 1024
    trial, ctrl = [np.memmap(path / "predictive_gaze.bin", mode="r", dtype=t, shape=(length,)) for path in (a, b)]

    def compare(lo, hi):
        return {k: int((trial[k][lo:hi] != ctrl[k][lo:hi]).sum()) for k in t.names}

    mid = 2500 * 1024
    out = dict(
        limit=limit,
        frames=length,
        lessons=n,
        diffs_step1=diffs,
        same_step1=[k for k in keys if k not in diffs],
        eye_differences=[compare(0, mid), compare(mid, length)],
        current=data,
        baseline=base,
        proxy=key_meet(log),
    )
    print("fixations", out["eye_differences"])
    for k, v in out["proxy"].items():
        s = v["all"]
        print(
            k,
            "world",
            s["world"].get("motor"),
            "belief",
            s["belief"].get("motor"),
            "roots",
            *(round(s[x]["root"], 4) for x in s),
        )
    print("monitors", data["monitor"], base["monitor"], data["served"])
    for s in ("2-2500", "2501-5000", "4501-5000"):
        if s in data["blocks"]:
            print(
                s,
                *(
                    np.round(
                        [q["blocks"][s][k] for k in ("g1", "movement", "reward_forecast_1", "sec_per_update")], 6
                    )
                    for q in (data, base)
                ),
            )
    dump(f"learning_{w}", out)


if __name__ == "__main__":
    for world in ("craftax", "maze"):
        schedule(world)
