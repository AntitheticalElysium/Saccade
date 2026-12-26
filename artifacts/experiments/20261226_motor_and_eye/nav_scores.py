"""Compare autonomous trajectories using a maze, never a step, as sampling unit."""

from pathlib import Path
import sys, json
import numpy as np

D = Path(__file__).resolve().parent
sys.path.insert(0, str(D.parent / "20261226_memory_review"))
from paired import estimate


def metrics(y):
    a = y["command"]
    paid = y["reward"]
    shift = y["shift"]
    coach, noticed, shown = y["advice"].transpose(2, 0, 1)

    def ratio(x, cond):
        return np.where(cond, x, 0.0).sum(0) / np.maximum(1, cond.sum(0))

    visits = lambda xyz: len(np.unique(xyz[:, :2] // 2, axis=0))
    # Rigid turning in place has small displacement. Count nonproductive
    # groups of 16 steps, whether they occur at the beginning or end.
    n, b = paid.shape
    span = n // 16
    still = np.sum(shift[: span * 16].reshape(span, 16, b), 1) < 0.5
    k = 16 * span
    back = np.linalg.norm(y["xyz"][15:k:16, :] - y["xyz"][:k:16, :], axis=-1) < 0.5
    assert paid.min() >= 0.0
    t = np.minimum(n, np.where(paid > 0, np.arange(1, n + 1)[:, None], n).min(0))
    return dict(
        reward=paid.sum(0),
        first_half=paid[: n // 2].sum(0),
        late=paid[n // 2 :].sum(0),
        any_success=(paid > 0).any(0),
        at_least_two=paid.sum(0) >= 2,
        first_censored=t,
        m=shift.sum(0),
        squares=np.array([visits(z) for z in y["xyz"].transpose(1, 0, 2)]),
        match=ratio(a == coach, coach < 6),
        known=ratio(a == coach, (coach < 6) & (noticed != 0)),
        advice=(coach < 6).mean(0),
        no_travel=still.mean(0),
        local=back.mean(0),
        stasis=(a[1:] == a[:-1]).mean(0),
        loop=((a[2:] == a[:-2]) & (a[1:-1] != a[:-2])).mean(0),
        visited=noticed.mean(0),
        seen=shown.mean(0),
        off_target=((y["touched"] != 0) & (paid == 0)).mean(0),
    )


def score(source):
    d = D / "run" / source
    info = json.loads((d / "options.json").read_text())
    arms = info["arms"]
    data = []
    tapes = {}
    clock = {}
    summaries = {}
    for r in info["runs"]:
        by_arm = []
        for name in arms:
            by_map = []
            for a in range(0, info["mazes"], info["batch"]):
                v = dict(np.load(d / f"{r}_{name}_{a}.npz"))
                assert np.array_equal(v["seeds"], info["first"] + a + np.arange(info["batch"]))
                assert np.array_equal(v["fix"], tapes.setdefault(a, v["fix"]))
                by_map.append(metrics(v))
                clock.setdefault(r + "_" + name, []).append([float(v["startup"]), float(v["play"])])
            by_arm.append({k: np.concatenate([row[k] for row in by_map]) for k in by_map[0]})
        data.append(by_arm)
    ref = arms.index("parallel")
    for k in data[0][0]:
        z = np.array([[m[k] for m in row] for row in data], float)
        m = z.mean(0)
        a = estimate(np.vstack([m, m - m[ref]]), np.arange(m.shape[-1]))
        summaries[k] = {q: dict(mean=a[i], delta=a[len(arms) + i], seeds=z.mean(-1)[:, i]) for i, q in enumerate(arms)}
        print(k, *[(q, round(u["mean"][0], 4), np.round(u["delta"], 4).tolist()) for q, u in summaries[k].items()])
    (D / f"{source}.json").write_text(
        json.dumps(
            dict(info=info, scores=summaries, clock=clock, by_map=data), indent=1, default=lambda x: x.tolist(), allow_nan=False
        )
        + "\n"
    )


if __name__ == "__main__":
    score(sys.argv[1])
