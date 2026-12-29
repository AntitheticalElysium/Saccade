"""Check the candidate ranking against actual position errors and the geometry update."""

import numpy as np
import json
import torch
from pathlib import Path

H = Path(__file__).resolve().parent
ROOT = H.parents[2]
PANEL = Path.home() / ".cache/saccade_runs/20261223_maze_judge/panel/dev.npz"
S = H / "run"
g = np.load(PANEL)["mazes"]
K = np.deg2rad(20.0)
rng = np.random.default_rng(2744)


def uncertainty(z, rounds=5000):
    a = np.asarray(z)
    assert len(a) == 24
    by = a.reshape(24, -1).mean(1)
    draw = np.random.default_rng(2750).integers(0, 24, (rounds, 24))
    return [by.mean(), *np.quantile(by[draw].mean(1), [0.025, 0.975])]


def se2():
    out = {}
    for drift in [0, 1]:
        v = []
        for a in sorted(S.glob("choices-??.npz")):
            with np.load(a) as q:
                n = int(q["maze"])
                if n == 0:
                    continue
                sh, slot = g[n]
                epi = torch.load(
                    ROOT / f"artifacts/maze_v2/shard-{sh:06d}.pt",
                    weights_only=False,
                    mmap=True,
                    map_location="cpu",
                )["episodes"][slot]
                xyz = epi["geometry"][:, 336:338].numpy().astype(float)
                rows = []
                for i in range(drift, 6, 2):
                    E = q["residual"][i]
                    loss = q["loss"][i].astype(float)
                    t = int(q["when"][i])
                    assert 256 <= t <= 768
                    a0 = xyz[t : t + 64] - xyz[t]
                    ang = E[:, 2, None] * K
                    x, y = a0.T
                    dx = E[:, 0, None] + (np.cos(ang) - 1) * x - np.sin(ang) * y
                    dy = E[:, 1, None] + np.sin(ang) * x + (np.cos(ang) - 1) * y
                    mean = np.hypot(dx, dy)[:, 32:].mean(1)
                    start = np.linalg.norm(E[:, :2], axis=1)
                    np.testing.assert_allclose(start, np.hypot(dx, dy)[:, 0])
                    choice = loss[:3, 1:32].mean(1).argmin()
                    future = loss[:, 32:].mean(1)
                    good = (start < 0.25 - 1.0e-8) & (np.abs(ang[:, 0]) < np.deg2rad(5) - 1.0e-8)
                    rows.append(
                        dict(
                            later_improve=future[0] - future[choice],
                            initial_xy=start[0],
                            selected_xy=start[choice],
                            initial_gain=start[0] - start[choice],
                            xy_over_25=start[choice] > start[0] + 0.25,
                            path_base=mean[0],
                            path_choice=mean[choice],
                            path_gain=mean[0] - mean[choice],
                            path_over_25=mean[choice] > mean[0] + 0.25,
                            lower_loss_worse=(future[choice] < future[0]) and (mean[choice] > mean[0] + 0.25),
                            best_possible=good.any(),
                            start_ok=good[0],
                            selected_ok=good[choice],
                            no_prior=future[3],
                            exact=future[4],
                            stay=future[0],
                            judge=future[choice],
                            silent_wins=future[3] < future[choice],
                            silent_proposal=loss[3, 1:32].mean() < loss[choice, 1:32].mean(),
                        )
                    )
                v.append(rows)
        assert len(v) == 24
        metrics = {k: np.array([[o[k] for o in row] for row in v]) for k in v[0][0]}
        value = {k: uncertainty(z) for k, z in metrics.items()}
        draw = np.random.default_rng(128).integers(0, 24, (6000, 24))
        denom = metrics["stay"].mean(1)[draw].sum(1)
        value["relative_reduction"] = [
            1 - metrics["judge"].mean() / metrics["stay"].mean(),
            *np.quantile(1 - metrics["judge"].mean(1)[draw].sum(1) / denom, [0.025, 0.975]),
        ]
        print(
            "translation + rotation" if drift else "translation",
            {
                k: np.round(value[k], 4).tolist()
                for k in [
                    "initial_gain",
                    "path_gain",
                    "lower_loss_worse",
                    "relative_reduction",
                    "best_possible",
                    "silent_wins",
                ]
            },
        )
        out[str(drift)] = value
    return out


def ambiguity():
    # Same noisy signal per row reused across every corner, as declared.
    import itertools

    q = [dict(np.load(p)) for p in sorted(S.glob("slope??.npz")) if p.stem != "slope00"]
    out = {}
    assert len(q) == 24
    for d in (2, 3):
        signs = np.array(list(itertools.product([-1.0, 1.0], repeat=d)))
        votes = rng.multinomial(16, [1.0 / len(signs)] * len(signs), size=10000)
        x = []
        for point in q:
            home = -point[f"d{d}_offset"]
            home /= np.linalg.norm(home, axis=-1, keepdims=True)
            base = point[f"d{d}_off"][:, 0].mean(1)
            shift = point[f"d{d}_10"][:, :, 0].mean(-1)
            g = (base[:, None] - shift)[:, :, None] * signs
            steps = votes @ g
            align = (steps * home[:, None]).sum(-1) / np.linalg.norm(steps, axis=-1).clip(1.0e-14)
            x.append((align >= np.sqrt(0.5)).mean(1))
        out[str(d)] = uncertainty(x)
    return out


def arithmetic():
    a = 0.1
    length = 64
    z = np.ones(length)
    steps = []
    for _ in range(3):
        update = -a * z
        path = 1 + np.cumsum(update)
        steps.append(path[-1])
        z = np.r_[1.0, path[:-1]]
    exact = (1.0 - a) ** length
    assert abs(steps[-1] + 26.904) < 1.0e-8
    # For known attention weights and absolute position proposals, the
    # prefix operation on affine pairs is associative. Double the span each pass.
    poses = np.array([0.0] * length)
    v = np.random.default_rng(4).normal(size=length)
    gains = np.linspace(0.02, 0.15, length)
    A = 1.0 - gains
    B = A * v + gains * poses
    x = 1.0
    seq = []
    for aa, bb in zip(A, B):
        x = aa * x + bb
        seq.append(x)
    for lag in (1, 2, 4, 8, 16, 32):
        B[lag:] = A[lag:] * B[:-lag] + B[lag:]
        A[lag:] = A[lag:] * A[:-lag]
    err = float(abs(A + B - seq).max())
    assert err < 1.0e-12
    return dict(
        stale_rounds=steps,
        causal_endpoint=exact,
        affine_error=err,
        early_constant_steps=[0.4, -0.4],
        constant_teacher_gradient=0,
    )


if __name__ == "__main__":
    result = dict(candidate=se2(), signs=ambiguity(), math=arithmetic())
    print(result["signs"], result["math"])
    (H / "checks.json").write_text(
        json.dumps(result, indent=1, allow_nan=False, default=lambda v: v.tolist()) + "\n"
    )
