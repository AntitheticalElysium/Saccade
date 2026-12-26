"""Transfer the matched training and eye readings. Work only from released logs.

Separate the candidate, the deployed distribution, and the actually drawn
locations, which are scored on different observations.
"""

import sys, json
import numpy as np
import yaml
from progress import HERE, RUN, read

RUNS = {
    "old": RUN.parents[1] / "saccade_ap15" / "p1_world1",
    "pilot": RUN.parents[1] / "saccade_asking_craftax" / "p1_world1",
    "new": RUN,
}
GATES = ("visual", "reward", "changed_reward", "continued", "termination")
TRACE = np.dtype([("episode", "<i8"), ("time", "<i4"), ("window", "u1"), ("probability", "<f4")])
EVAL = yaml.safe_load((HERE / "arm/craftax/saccade/m0.yaml").read_text())["fixation"]["predictive_eye"]["release"]


def margin(k):
    return EVAL["visual_margin" if k == "visual" else "outcome_margin"]


def misses(eye, comp="candidate", upper=False):
    row = eye["readings"][comp]
    if not row:
        return []
    return [
        k
        for k in GATES
        if (row[k] is None and not upper)
        or (row[k] is not None and row[k]["upper" if upper else "lower"] < -margin(k))
    ]


def stats(rows, lo, hi):
    return {
        k: float(np.mean([r[k] for r in rows if lo < r["frames"] <= hi]))
        for k in (
            "g1",
            "tsp",
            "rec",
            "reward",
            "cont",
            "reward_forecast_1",
            "reward_forecast_8",
            "cont_forecast",
            "movement",
            "grad_norm",
        )
        if k in rows[-1]
    }


def read_tape(folder, start, stop):
    path = folder / "predictive_gaze.bin"
    if not path.exists() or path.stat().st_size < stop * TRACE.itemsize:
        return None
    tape = np.memmap(path, dtype=TRACE, mode="r", offset=start * TRACE.itemsize, shape=(stop - start,))
    fix = tape["window"].astype(int)
    p = tape["probability"]
    assert (fix < 49).all() and np.isfinite(p).all() and (p > 0).all() and (p <= 1).all()
    h = np.bincount(fix, minlength=49).astype(float)
    h /= h.sum()
    y, x = np.divmod(fix, 7)
    # A center in the last 2 of 7 rows includes at least one HUD row in
    # Craftax's 7 terrain rows and 2 body rows.
    return dict(
        n=len(fix),
        frequencies=h.reshape(7, 7),
        location_entropy_nats=-np.sum(h * np.log(h.clip(1.0e-25))),
        mean_log_propensity=np.log(p).astype(float).mean(),
        hud=float((y >= 5).mean()),
        middle=float(((y == 2) & (x == 3)).mean()),
        peak=h.max(),
    )


def track(role, locations=False):
    folder = RUNS[role]
    rows = read(folder / "log.jsonl")
    eye = read(folder / "predictive_gaze.jsonl")
    choices = [v for v in eye if "learned_fraction" in v]
    release = {e["release_frames"]: e for e in eye if "status" in e}
    times = {e["update"]: e["eye_release_seconds"] for e in rows if "eye_release_seconds" in e}
    checkpoints = [t for t in rows if "monitor" in t]
    logs = [t for t in rows if "steps" in t]
    f = 0
    s = 0
    deployed = 0
    out = []
    for row in checkpoints:
        u, n = row["update"], row["frames"]
        e = release[n]
        guard = misses(e)
        harm = misses(e, "versus", True)
        assert e["passed"] == (not guard and not harm), (role, n, e["status"], guard, harm)
        deployed = e["served_version"]
        section = choices[s:u]
        assert sum(c["chunk_frames"] for c in section) == n - f
        hist = [r for r in logs if s < r["update"] <= u]
        speed = np.array([r["sec_per_update"] for r in hist if r["update"] > s + 25])
        blocks = np.asarray([v["chunk_frames"] for v in section])
        fraction = np.average([v["learned_fraction"] for v in section], weights=blocks)
        token = row["monitor"]["raw_token_statistics"]
        slot = dict(
            age=row["checkpoint"],
            frames=n,
            update=u,
            monitor=row["monitor"]["g1"],
            by_corpus=row["monitor"]["corpora"],
            statistics=token,
            first=f,
            recent=stats(hist, max(f, n - 512000), n),
            step_seconds_mean=speed.mean(),
            step_seconds_median=np.median(speed),
            peak=max(x["peak_gib"] for x in hist),
            qualification_seconds=times.get(u),
            status=e["status"],
            candidate=e["version"],
            served=deployed,
            candidate_failed=guard,
            worse_than_served=harm,
            labels=section[-1]["labels"],
            eye_updates=section[-1]["head_updates"],
            acquisition_mixture=fraction,
            evidence=e["readings"],
        )
        if locations:
            slot["looks"] = read_tape(folder, f, n)
        out.append(slot)
        print(
            role,
            slot["age"],
            u,
            round(slot["monitor"], 7),
            "s",
            round(float(speed.mean()), 3),
            "active",
            round(float(fraction), 3),
            e["status"],
            guard,
            harm,
            "serving",
            deployed,
        )
        f, s = n, u
    return out


def build(closures=False):
    entries = {k: track(k, k == "new" and closures) for k in RUNS}
    for a in entries["new"]:
        for b in ("old", "pilot"):
            match = [x for x in entries[b] if x["frames"] == a["frames"]]
            if match:
                a["vs_" + b] = a["monitor"] / match[0]["monitor"] - 1
    name = "training_summary" if closures else "interim"
    folder = HERE if closures else HERE / "run"
    path = folder / (name + ".json")
    path.write_text(json.dumps(entries, indent=1, allow_nan=False, default=lambda a: a.tolist()) + "\n")
    return entries


if __name__ == "__main__":
    build(len(sys.argv) > 1 and sys.argv[1] == "final")
