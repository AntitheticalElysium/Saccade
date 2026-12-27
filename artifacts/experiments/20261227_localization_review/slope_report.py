"""Read the fixed 64-frame loss surfaces with a ground-truth-free probe, then grade."""

from pathlib import Path
import numpy as np
import json
import itertools

HERE = Path(__file__).resolve().parent
GAMES = list(range(25, 48, 2)) + list(range(49, 94, 4))
rng = np.random.default_rng(284)
draw = rng.integers(len(GAMES), size=(6000, len(GAMES)))


def ci(z):
    a = np.asarray(z)
    assert a.shape[:2] == (len(GAMES), 3)
    groups = a.mean(tuple(range(1, a.ndim)))
    cross = groups[draw].mean(1)
    return np.array([groups.mean(), *np.quantile(cross, [0.025, 0.975])])


def by_dist(metric, r):
    return {str(m): metric[r == m].mean() for m in (0.25, 0.5, 1.0)}


def report():
    saved = []
    for game in GAMES:
        with np.load(HERE / "run" / f"slope{game:02d}.npz") as h:
            assert h["idx"] == game
            saved.append(dict(h))

    def row(key):
        return np.stack([a[key] for a in saved])

    r = row("radius")
    ans = dict(mazes=GAMES, large=int((row("size") == 15).sum()), starts=[256, 512, 768])
    for di in [2, 3]:
        base = f"d{di}_"
        v = row(base + "offset")
        directions = np.asarray(list(itertools.product([-1.0, 1.0], repeat=di)))
        extract = row(base + "draw")
        used = directions[extract]
        assert np.allclose(np.linalg.norm(v[..., :2], axis=-1), r)

        def angular(g):
            normal = -v / np.linalg.norm(v, axis=-1, keepdims=True)
            if g.ndim == 4:
                normal = normal[:, :, None, :]
            cosine = ((g * normal).sum(-1) / np.linalg.norm(g, axis=-1).clip(1e-17)).clip(-1, 1)
            return np.degrees(np.arccos(cosine))

        for level, metric in enumerate(("flow", "coarse")):

            def loss(k):
                return row(k)[..., level, :].astype(float).mean(-1)

            ref, off, half = loss("target"), loss(base + "off"), loss(base + "half")
            out = ans[f"{di}d_{metric}"] = dict(
                exact_better=ci(ref < off),
                half_better=ci(half < off),
                cost_ratio=[
                    off.mean() / ref.mean(),
                    half.mean() / ref.mean(),
                    loss("removed").mean() / ref.mean(),
                ],
            )
            for cm in [5, 10, 20] if di == 2 else [10]:
                q = loss(base + str(cm))
                # One nudge from the baseline. A signed step is already
                # centered since directions and inverse signs are identical.
                votes = (off[..., None] - q)[..., None] * directions / (0.01 * cm)
                random16 = (
                    (off[..., None] - np.take_along_axis(q, extract, -1))[..., None] * used / (0.01 * cm)
                )
                # The average homogeneous nudge does not identify a unique
                # time, irrespective of the number of probes averaged.
                value = {}
                for name, g in [("one", votes), ("sixteen", random16.mean(-2)), ("balanced", votes.mean(-2))]:
                    theta = angular(g)
                    good = theta <= 45
                    hit = good.mean(-1) if good.ndim == 3 else good
                    value[name] = dict(
                        mean=ci(good),
                        count=float(hit.sum()),
                        by_distance=by_dist(hit, r),
                        median_deg=np.median(theta),
                        away=ci(theta > 90),
                        zero=float(np.mean(np.linalg.norm(g, axis=-1) < 1e-17)),
                        angles=theta if cm == 10 else [],
                    )
                    if metric == "flow":
                        print(
                            di,
                            metric,
                            cm,
                            name,
                            np.round(ci(good), 4),
                            round(float(np.median(theta)), 2),
                            by_dist(hit, r),
                        )
                out[str(cm)] = value
    # Exact example of a hidden drift mode under a common perturbation.
    x = np.array([0.4, -0.4])

    def objective(v):
        return float(np.mean(v * v))

    q = (objective(x + 0.1) - objective(x - 0.1)) / 0.2
    assert abs(q) < 1.0e-12
    ans["two_step"] = dict(
        original=objective(x), common_move=objective(x + 0.1), central_gradient=q, individual=(-x).tolist()
    )
    (HERE / "directions.json").write_text(
        json.dumps(ans, default=lambda x: x.tolist(), allow_nan=False, indent=1) + "\n"
    )


if __name__ == "__main__":
    report()
