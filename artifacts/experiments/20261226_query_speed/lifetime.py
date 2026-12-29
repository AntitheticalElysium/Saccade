"""Schedule-weighted, measured throughput. Never label a projected cost a finished training."""

from records import np, save, bootstrap, ci
from prices import read, scores


def stage(world, tag):
    rows = read(f"ap_{world}_{tag}")
    sample = lambda r: dict(
        method=r["view"],
        first_update=r["steps"][0]["u"],
        rate=float(scores(r).mean()),
        allocated=max(t["peak"] for t in r["steps"]),
        reserved=max(t["reserved"] for t in r["steps"]),
        median=float(np.median(scores(r))),
        eye=r["eye_mixture"],
        steps=len(scores(r)),
        short=int(r["options"]["steps"]),
        cold_s=r["steps"][0]["seconds"],
        q10_q90=np.percentile(scores(r), [10, 90]).tolist(),
    )
    for r in rows:
        assert "world" in r["view"].split("+")
        assert all(a["lessons"] == 0 for a in r["steps"])
        assert len(scores(r)) >= (39 if r["options"]["steps"] == 64 else 10)
    if len(rows) == 1:
        return dict(candidate=sample(rows[0]))
    assert len(rows) == 2
    a, b = sorted(rows, key=lambda r: len(r["view"]))
    for x, y in zip(a["steps"], b["steps"], strict=True):
        for k in ("u", "draw", "history", "action", "rng", "reward_seq", "lessons", "labels"):
            assert x[k] == y[k], k
    x, y = scores(a), scores(b)
    block = np.array([[x[ix].sum(), y[ix].sum()] for ix in np.array_split(np.arange(len(x)), min(10, len(x)))])
    rep = bootstrap(len(block)) @ block
    return dict(
        before=sample(a),
        candidate=sample(b),
        saving=ci(1 - rep[:, 1] / rep[:, 0]),
        order=[r["view"] for r in rows],
        different_updates=sum(x["gaze"] != y["gaze"] for x, y in zip(a["steps"], b["steps"])),
    )


def summary(world):
    old = read("history")["ap15" if world == "craftax" else "ap1_maze"]
    names = ["cold", "warm", "boot", "long"]
    other = ["news"] + (["booteye", "longeye"] if world == "maze" else [])
    s = {k: stage(world, k) for k in names + other}

    def price(a, b, c, d):
        return (a * 2500 + b * 2500 + c * 7500 + d * 12500) / 3600

    def price_of(path, late="boot", end="long"):
        return price(*(s[k][path]["rate"] for k in ["cold", "warm", late, end]))

    costs = dict(
        reference=price_of("before"),
        same_eye=price_of("candidate"),
        refresh_extra=(s["news"]["candidate"]["rate"] - s["news"]["before"]["rate"]) * 12500 / 3600,
        old_log_hours=old["0-15625"]["hours"],
        old_release_hours=old["0-15625"]["eye_release"],
    )
    if world == "maze":
        costs["served_after_two"] = price_of("candidate", "booteye", "longeye")
    costs["savings_fraction"] = 1 - costs["same_eye"] / costs["reference"]
    out = dict(samples=s, projection=costs)
    print(world, costs)
    for k, t in s.items():
        print(k, t.get("before", {}).get("rate", "-"), t["candidate"]["rate"], t.get("saving", ""), t["candidate"]["allocated"])
    return out


if __name__ == "__main__":
    import sys

    for w in sys.argv[1:]:
        save("project_" + w, summary(w))
