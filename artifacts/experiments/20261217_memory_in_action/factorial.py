"""Compare the four frozen policy families in real episodes. No outcome-based policy selection."""

from .core import np, read, write, measure, restore, save, log, cat
from .dataset import arr

ROLES = ["matched", "memory", "reference", "guided"]


def table(name):
    return cat([restore(f"{name}{g:04d}") for g in range(0, 320, 16)])


def get():
    x = restore("policy")
    for key in ["sensory", "factor"]:
        other = table(key)
        np.testing.assert_array_equal(other["ep"], x["ep"])
        x.update(other)
    return x


def stats(x, n, token):
    d = x[token + "_death"][:, :n]
    live = (d.cumsum(1) - d) == 0
    a = x[token + "_act"][:, :n]
    r = x[token + "_reward"][:, :n] * live
    s = x[token + "_step"][:, :n]
    actual = s.any(2) & live
    attempt = (a >= 1) & (a <= 4) & live
    engaged = (a == 5) & live
    prob = x[token + "_prob"][:, :n].astype(float)
    elig = x[token + "_ach"][:, :n]
    delta = np.diff(elig, axis=1, prepend=np.zeros_like(elig[:, :1], dtype=int)) * live[:, :, None]
    pos = np.cumsum(s, axis=1)
    count = live.sum(1)
    expected = -(prob * np.log(prob.clip(1.0e-12))).sum(2)
    useful = delta.sum(2) > 0
    return dict(
        total=(r * 0.997 ** np.arange(n)).sum(1),
        raw=r.sum(1),
        bad=np.minimum(0, r).sum(1),
        paid=(r >= 0.5).sum(1),
        achievements=delta.sum((1, 2)),
        length=count,
        dead=d.any(1).astype(float),
        requests=attempt.sum(1),
        moves=actual.sum(1),
        failed=(attempt & ~actual).sum(1),
        interacts=engaged.sum(1),
        new_interaction=(engaged & useful).sum(1),
        other=(live & ~attempt & ~engaged).sum(1),
        held=((a[:, 1:] == a[:, :-1]) & live[:, 1:]).sum(1),
        undo=((s[:, 1:] == -s[:, :-1]).all(2) & actual[:, 1:] & actual[:, :-1]).sum(1),
        area=np.array(
            [
                len(np.unique(np.vstack([np.zeros((1, 2)), row[:length]]), axis=0))
                for row, length in zip(pos, count)
            ]
        ),
        entropy=(expected * live).sum(1) / count,
    )


def assess(name, x, n):
    e = x["ep"]
    assert len(set(e)) == len(e) == 320
    np.testing.assert_array_equal(x["reference_fix"][:, 0], x["guided_fix"][:, 0])
    data = {k: stats(x, n, k) for k in ROLES}
    contrasts = {}
    for a, b in [
        ("memory", "reference"),
        ("memory", "matched"),
        ("guided", "reference"),
        ("guided", "memory"),
        ("reference", "matched"),
    ]:
        contrasts[a + "_" + b] = {k: measure(e, v, y=data[b][k]) for k, v in data[a].items()}

    def estimate(k):
        a, b, c, d = [data[x][k].astype(float) for x in ROLES]
        return dict(memory=(b + d - a - c) / 2, forecast=(c + d - a - b) / 2, interaction=(d - c) - (b - a))

    for k in ["memory", "forecast", "interaction"]:
        contrasts[k] = {j: measure(e, estimate(j)[k]) for j in data["memory"].keys()}
    save("decision_" + name, ep=e, **{q + "_" + k: d[k] for q, d in data.items() for k in d})
    log(name, [(q, round(d["total"]["mean"], 5)) for q, d in list(contrasts.items())[-3:]])
    return contrasts


def paired():
    x = get()
    b = table("replica")
    assert not set(x["ep"]) & set(b["ep"])
    # Keep the new repetition separate from the study that motivated it.
    out = dict(full=assess("full", x, 256), initial=assess("initial", x, 64), repeat=assess("repeat", b, 64))
    for row in ("initial", "full"):
        for k, v in out[row].items():
            if k == "memory_reference":
                expected = read("autonomy")["live"]["reference"]["early" if row == "initial" else "total"]
                assert abs(v["total"]["difference"] - expected["difference"]) < 1.0e-6
    records = {}
    for name, task in zip(ROLES, ["sight:aux", "store:aux", "sight:goal", "store:goal"]):
        p = restore("motor_test_" + task)
        scores = p["p_full"].mean(0)
        t = arr("dev", "actor", "expert")[:, 0]
        y = arr("dev", "actor", "act")[:, 0]
        hit = scores.argmax(1) == y
        records[name] = dict(
            nll=float(-np.log(scores[np.arange(len(y)), y][t]).mean()), acc=float(hit[t].mean())
        )
    out["ensemble_imitation"] = records
    write("factorial", out)


if __name__ == "__main__":
    paired()
