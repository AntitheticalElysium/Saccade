"""Cost and match audit for the predeclared duration and both production chunk shapes."""

import json, hashlib
import numpy as np
from .stats import SEEDS, ROOT, dump


def logs(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def join(seed, a, b):
    left = ROOT / f"{seed}_{a}"
    right = ROOT / f"{seed}_{b}"
    trace = np.dtype([("episode", "<i8"), ("time", "<i4"), ("window", "u1"), ("probability", "<f4")])
    x, y = [np.fromfile(d / "predictive_gaze.bin", dtype=trace) for d in (left, right)]
    for key in ("time", "episode"):
        assert np.array_equal(x[key], y[key])
    from .common import load
    import torch

    checkpoints = [load(d / "latest.pt") for d in (left, right)]
    u, v = checkpoints
    assert u["world_seed"] == v["world_seed"] and u["provenance"] == v["provenance"]
    for k in ("queue", "cur", "t", "uid", "rng"):
        assert u["streams"][k] == v["streams"][k]
    assert all(torch.equal(u["rng"][k], v["rng"][k]) for k in ("cpu", "cuda"))
    assert torch.equal(u["place"]["seen"], v["place"]["seen"])
    logx, logy = [logs(d / "predictive_gaze.jsonl") for d in (left, right)]

    def values(log, k):
        return [r[k] for r in log]

    for k in ("served_version", "version", "head_updates", "labels", "chunk_frames", "learned_fraction"):
        assert values(logx, k) == values(logy, k)
    assert np.allclose(values(logx, "learned_fraction"), 0.8)
    assert len(x) == sum(values(logx, "chunk_frames"))
    r, q = [logs(d / "log.jsonl") for d in (left, right)]
    for k in ("lr", "update", "steps", "frames"):
        assert values(r, k) == values(q, k)
    return dict(
        seed=seed,
        a=a,
        b=b,
        frames=len(x),
        stream_tape_sha256=hashlib.sha256(
            x[["episode", "time"]].copy().astype([("episode", "<i8"), ("time", "<i4")]).tobytes()
        ).hexdigest(),
        identical_actions_and_episodes=True,
        fixation_agreement=float((x["window"] == y["window"]).mean()),
        candidate_version=logx[-1]["version"],
        served_version=logx[-1]["served_version"],
        head_updates=logx[-1]["head_updates"],
    )


def timings(sub):
    x = logs(sub / "log.jsonl")
    result = {}
    for k, n, warm in [(64, 12500, 4), (256, 3125, 2)]:
        rows = [r for r in x if r["steps"] == k]
        t = np.array([v["sec_per_update"] for v in rows])
        subtime = t[warm:]
        result[str(k)] = dict(
            seconds=float(subtime.mean()),
            median=float(np.median(subtime)),
            n=len(subtime),
            peak_gib=max(r["peak_gib"] for r in rows),
            overhead_at_start_s=float(t[:warm].sum() - warm * subtime.mean()),
            hours=float(n * subtime.mean() / 3600),
        )
    result["hours"] = sum(r["hours"] for r in result.values())
    return result


def summary(x):
    seq = list(x)
    out = {k: float(np.mean([r[k]["seconds"] for r in seq])) for k in ("64", "256")}
    out["hours"] = float(np.mean([r["hours"] for r in seq]))
    out["startup_s"] = float(sum(np.mean([r[k]["overhead_at_start_s"] for r in seq]) for k in ("64", "256")))
    return out


def difference(a, b):
    return dict(
        percent=100 * (a["hours"] / b["hours"] - 1),
        minutes=(a["hours"] - b["hours"]) * 60,
        per_length_percent={k: 100 * (a[k] / b[k] - 1) for k in ("64", "256")},
    )


def main():
    info = {}
    pairs = []
    stats = {}
    extra = {}
    for seed in SEEDS:
        for arm in ("native", "spatial", "timed_plain", "timed_native", "timed_spatial"):
            path = ROOT / f"{seed}_{arm}"
            if (path / "done.json").exists():
                info[path.name] = timings(path)
                if not arm.startswith("timed"):
                    log = logs(path / "log.jsonl")
                    stats[path.name] = {
                        k: [
                            float(np.mean([r[k] for r in keep]))
                            for keep in (log[:32], log[32:128], log[128:256], log[256:])
                        ]
                        for k in ("g1", "sensor_loss", "reward", "cont", "tsp", "rec", "grad_norm")
                    }
        for a, b in [
            ("native", "spatial"),
            ("timed_plain", "timed_spatial"),
            ("timed_plain", "timed_native"),
        ]:
            if all(f"{seed}_{name}" in info for name in (a, b)):
                pairs.append(join(seed, a, b))
    for arm in ("native", "spatial"):
        file = ROOT / f"73034_{arm}/monitor.json"
        if file.exists():
            x = json.load(open(file))
            extra[arm] = {k: x[k] for k in ("release_s", "save_pair_s", "monitor_s")}
            extra[arm]["per_pass_hours"] = sum(extra[arm].values()) * 10 / 3600
    out = dict(cost=info, match=pairs, learning=stats, checkpoint=extra)
    for name, a, b in [
        ("warmed", "timed_spatial", "timed_plain"),
        ("paired_training", "spatial", "native"),
        ("movement_only", "timed_native", "timed_plain"),
        ("phases_only", "timed_spatial", "timed_native"),
    ]:
        valid = [seed for seed in SEEDS if all(f"{seed}_{arm}" in info for arm in (a, b))]
        if not valid:
            continue
        x, y = [summary(info[f"{seed}_{arm}"] for seed in valid) for arm in (a, b)]
        out[name] = {a: x, b: y, "difference": difference(x, y)}
        if len(extra) == 2 and name != "movement_only":

            def long(clock, arm):
                return dict(
                    hours=clock["hours"] + extra[arm]["per_pass_hours"] + clock["startup_s"] / 3600,
                    **{k: clock[k] for k in ("64", "256")},
                )

            total_a, total_b = long(x, "spatial"), long(y, "native")
            out[name]["total"] = {a: total_a, b: total_b, "difference": difference(total_a, total_b)}
        print(name, out[name])
    dump(ROOT / "cost.json", out)


if __name__ == "__main__":
    main()
