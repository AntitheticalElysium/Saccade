"""Does the fit of a proposed alignment already predict its subsequent value?
Exploratory paired cross-fit on saved errors, never supply a future loss at inference.
"""

from pathlib import Path
import numpy as np
import json

H = Path(__file__).resolve().parent
GAMES = list(range(26, 48, 2)) + [48] + list(range(50, 95, 4))


def load():
    cases = [dict(np.load(H / "run" / f"choices-{i:02d}.npz")) for i in GAMES]
    ordered = []
    for x in cases:
        a = np.lexsort((x["turn"], x["radius"]))
        ordered.append({k: v[a] for k, v in x.items() if v.ndim})
    return {k: np.stack([v[k] for v in ordered]) for k in ordered[0]}


def choose(hints, values):
    n = len(hints)
    pair = np.arange(n) % (n // 2)
    shot = np.zeros((n, 6, 3))
    wrong = shot.copy()
    for k in range(n // 2):
        test = pair == k
        d = hints[~test].reshape(-1, 7)
        mu, sd = d.mean(0), d.std(0).clip(1e-8)
        x = (d - mu) / sd
        target = values[~test].reshape(-1)
        coef = np.linalg.solve(x.T @ x + np.eye(7), x.T @ (target - target.mean()))
        shot[test, :, 1:] = target.mean() + ((hints[test] - mu) / sd) @ coef
        wrong[test] = shot[test][::-1]
    return shot, wrong


def main():
    from checks import K
    import torch

    data = load()
    n = len(data["hints"])
    assert n == 24 and np.isfinite(data["hints"]).all()
    assert np.all(data["radius"] == data["radius"][:1]) and np.all(data["turn"] == data["turn"][:1])
    cue = data["hints"].reshape(n, 6, 2, 7)
    early = data["loss"][:, :, :3, 1:32].astype(float).mean(-1)
    later = data["loss"][:, :, :3, 32:].astype(float).mean(-1)
    response = early[:, :, :1] - early[:, :, 1:]
    pred, wrong = choose(cue, response)
    for i in range(n):
        mask = np.arange(n) % 12 == i % 12
        altered = response.copy()
        altered[mask] = np.random.default_rng(i).normal(size=altered[mask].shape)
        check, test = choose(cue, altered)
        np.testing.assert_array_equal(check[mask], pred[mask])
        np.testing.assert_array_equal(test[mask], wrong[mask])
    d = data["residual"]
    xy = np.linalg.norm(d[..., :2], axis=-1)
    angle = np.abs(d[..., 2] * 20.0)
    path = np.zeros_like(xy)
    maps = np.load(Path.home() / ".cache/saccade_runs/20261223_maze_judge/panel/dev.npz")["mazes"]
    for i, g in enumerate(GAMES):
        j, c = maps[g]
        pos = (
            torch.load(
                H.parents[1] / f"maze_v2/shard-{j:06d}.pt", map_location="cpu", mmap=True, weights_only=False
            )["episodes"][c]["geometry"][:, 336:338]
            .numpy()
            .astype(float)
        )
        for k, t in enumerate(data["when"][i]):
            x, y = (pos[t + 32 : t + 64] - pos[t]).T
            e = d[i, k]
            a = e[:, 2, None] * K
            dx = e[:, 0, None] + (np.cos(a) - 1) * x - np.sin(a) * y
            dy = e[:, 1, None] + np.sin(a) * x + (np.cos(a) - 1) * y
            path[i, k] = np.hypot(dx, dy).mean(1)
    init = np.zeros((n, 6), int)
    choices = {
        "stay": init,
        "narrow": init + 1,
        "wide": init + 2,
        "cue": pred.argmax(-1),
        "exchanged": wrong.argmax(-1),
        "retrospective": early.argmin(-1),
    }
    groups = np.random.default_rng(161965).integers(12, size=(10000, 12))

    def ci(v):
        avg = v.reshape(2, 12, -1).mean((0, 2))
        return [avg.mean(), *np.quantile(avg[groups].mean(1), [0.025, 0.975])]

    report = {}
    for sub, ix in [("both", slice(None)), ("translation", slice(0, None, 2)), ("turn", slice(1, None, 2))]:
        result = report[sub] = {}

        def take(y, which):
            z = np.take_along_axis(y, choices[which][..., None], axis=-1)[..., 0]
            return z[:, ix]

        for key, index in choices.items():
            rates = result[key] = dict(
                choice=np.bincount(index[:, ix].ravel(), minlength=3),
                score=ci(take(later, key)),
                xy=ci(take(xy, key)),
                path=ci(take(path, key)),
                hit=ci((take(xy, key) < 0.25 - 1.0e-8) & (take(angle, key) < 5 - 1.0e-8)),
                path_worse_quarter=ci(take(path, key) - take(path, "stay") > 0.25),
            )
            for other in ("stay", "narrow", "exchanged"):
                rates[f"gain_over_{other}"] = ci(take(later, other) - take(later, key))
                rates[f"xy_gain_over_{other}"] = ci(take(xy, other) - take(xy, key))
                rates[f"path_gain_over_{other}"] = ci(take(path, other) - take(path, key))
            if key == "cue":
                print(
                    sub,
                    key,
                    rates["choice"],
                    "later loss saved",
                    np.round(rates["gain_over_stay"], 6),
                    "path saved",
                    np.round(rates["path_gain_over_stay"], 4),
                    "over swapped",
                    np.round(rates["gain_over_exchanged"], 6),
                )
    (H / "immediate.json").write_text(
        json.dumps(report, indent=1, default=lambda a: a.tolist(), allow_nan=False) + "\n"
    )
    assert not torch.cuda.is_initialized()


if __name__ == "__main__":
    main()
