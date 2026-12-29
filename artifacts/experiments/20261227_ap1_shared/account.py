"""Attribute measured AP1 wall time including evaluation, publication, cold starts and saves."""

import json, datetime, sys, numpy as np
from progress import RUN, HERE, read

START = datetime.datetime(2026, 12, 26, 16, 6, 55, tzinfo=datetime.timezone.utc)


def compute():
    p = RUN / "log.jsonl"
    lines = read(p)
    entries = [x for x in lines if "steps" in x]
    trained = {r["update"]: r for r in entries}
    release = [x for x in lines if "eye_release_seconds" in x]
    checks = [x for x in lines if "monitor" in x]
    now = p.stat().st_mtime
    assert all(r["update"] in trained for r in checks)
    absorbed = set(c["update"] for c in checks)
    assert not release or min(v["eye_release_seconds"] for v in release) > 0
    intervals = {}
    prev = 0
    for r in entries:
        u = r["update"]
        k = r["steps"]
        duration = (u - prev) * r["sec_per_update"]
        frame = r["frames"]
        name = "64 before bootstrap" if u <= 5000 else ("64 bootstrap" if u <= 12500 else "256")
        assert k == (64 if u <= 12500 else 256)
        arr = intervals.setdefault(name, [])
        arr.append([duration, u - prev, prev in absorbed, prev == 0])
        prev = u
    update = 0.0
    summary = {}
    for k, bins in intervals.items():
        steps = np.asarray(bins)
        d, n, l, c = steps.T
        estimate = (l + c) == 0
        typical = d[estimate].sum() / n[estimate].sum()
        # Count ordinary time at the phase-wide rate for intervals that also include a reading.
        regulated = typical * n.sum()
        update += regulated
        summary[k] = dict(
            updates=int(n.sum()),
            observed=int(n[estimate].sum()),
            mean=typical,
            median=float(np.median((d / n)[estimate])),
            seconds=regulated,
        )
    wall = float(now - START.timestamp())
    qualify = sum(x["eye_release_seconds"] for x in release)
    summary.update(
        last_update=prev,
        release_count=len(release),
        monitor_count=len(checks),
        active_update_seconds=update,
        release_seconds=qualify,
        other_time=wall - update - qualify,
        wall=wall,
        start=START.isoformat(),
        measured_through=datetime.datetime.fromtimestamp(now, datetime.timezone.utc).isoformat(),
        latest_frames=frame,
        peak=max(x["peak_gib"] for x in entries),
    )
    return summary


if __name__ == "__main__":
    out = compute()
    print(json.dumps(out, indent=1))
    if sys.argv[1:] == ["final"]:
        assert (out["monitor_count"], out["last_update"], out["latest_frames"]) == (10, 15625, 25600000)
        (HERE / "wall.json").write_text(json.dumps(out, indent=1) + "\n")
