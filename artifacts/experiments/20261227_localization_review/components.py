"""Compare trust in one complete correction with separate trust in shift and heading."""

from choices import HERE, propose, remaining, losses, GAMES as TRAIN, O
from stretch import FILE, DEV, TR, M, D, GAMES as TEST, episode, YAW
import json
import time
import sys
import numpy as np
import torch

NAMES = ["clean", "xy", "turn", "both"]
assert not set(TRAIN) & set(TEST) and len(TRAIN) == len(TEST) == 24


@torch.no_grad()
def record():
    torch.cuda.set_per_process_memory_fraction(0.76)
    TR.pin_kernels()
    ck = torch.load(FILE, map_location="cpu", weights_only=False, mmap=True)
    cfg = ck["cfg"]
    m = M.M0(cfg).to(DEV).eval().requires_grad_(False)
    m.load_state_dict(ck["model"])
    samples = np.concatenate(
        [np.load(O.LIVES / f"maze-{j:02d}.npz")["look"].astype(np.float32) for j in range(1, 5)]
    )
    norm = samples.mean((0, 1)), samples.std((0, 1))
    tic = time.monotonic()
    for i in TRAIN + TEST:
        path = HERE / "run" / f"comp-{i:02d}.npz"
        if path.exists():
            continue
        with TR.autocast(DEV, cfg):
            w, st, size = episode(m, cfg, i)
            sequence = np.random.default_rng([1330, i]).permutation([0.25, 0.5, 1.0])
            values = []
            for k, (t, rad) in enumerate(zip([256, 512, 768], sequence)):
                rng = np.random.default_rng([6172, i, t])
                az = rng.uniform(-np.pi, np.pi)
                shift = rad * np.array([np.cos(az), np.sin(az), 0.0])
                yaw = rad * np.array([0.0, 0.0, rng.choice([-1.0, 1.0])])
                for ix, v in enumerate([np.zeros(3), shift, yaw, shift + yaw]):
                    jump, info = propose(i, w, t, v, norm)
                    comb = np.array([[*jump[a, :2], jump[b, 2]] for a in range(3) for b in range(3)])
                    err = remaining(v, comb)
                    loss = losses(m, cfg, w, st, i, t, err, False)
                    if i in TRAIN and ix in (1, 3):
                        j = k * 2 + (ix == 3)
                        with np.load(HERE / "run" / f"choices-{i:02d}.npz") as z:
                            np.testing.assert_allclose(z["offers"][j], jump, atol=0.0001, rtol=0.0001)
                            np.testing.assert_allclose(z["error"][j], v, atol=0.0001)
                            assert abs(z["loss"][j, :3] - loss[[0, 4, 8]]).mean() < 1.0e-4
                    geometry = M.SP.eye(w["c"]["position"])[0, t : t + 64, :2].float().cpu().numpy()
                    x, y = (geometry[32:] - geometry[:1]).T
                    a = err[:, 2, None] * YAW
                    dx = err[:, 0, None] + (np.cos(a) - 1) * x - np.sin(a) * y
                    dy = err[:, 1, None] + np.sin(a) * x + (np.cos(a) - 1) * y
                    value = dict(
                        kind=ix,
                        when=t,
                        scale=rad,
                        hints=info.reshape(2, 7),
                        offers=jump,
                        loss=loss,
                        error=err,
                        travel=np.hypot(dx, dy).mean(1),
                    )
                    values.append(value)
            with path.with_suffix(".partial").open("wb") as f:
                np.savez_compressed(
                    f, **{k: np.stack([v[k] for v in values]) for k in values[0]}, maze=i, size=size
                )
            path.with_suffix(".partial").replace(path)
            del w, st
            D.shard.cache_clear()
            print(
                i,
                size,
                round(time.monotonic() - tic, 2),
                round(torch.cuda.max_memory_allocated() / 2**30, 3),
                flush=True,
            )


def read(maps):
    rows = [dict(np.load(HERE / "run" / f"comp-{i:02d}.npz")) for i in maps]
    return {k: np.stack([q[k] for q in rows]) for k in rows[0]}


def rank(hints, fit, arms):
    loss = fit["loss"][:, :, :, 1:32].mean(-1)
    target = (loss[:, :, :1] - loss[:, :, arms]).reshape(-1)
    x = fit["hints"].reshape(-1, 7)
    mu = x.mean(0)
    sd = x.std(0).clip(min=1.0e-6)
    design = (x - mu) / sd
    b = np.linalg.solve(design.T @ design + np.eye(7), design.T @ (target - target.mean()))
    val = target.mean() + ((hints - mu) / sd) @ b
    return np.concatenate([np.zeros_like(val[..., :1]), val], -1).argmax(-1)


def report():
    fit = read(TRAIN)
    held = read(TEST)
    x = held["hints"]
    joint = rank(x, fit, [4, 8])
    where = rank(x, fit, [3, 6])
    heading = rank(x, fit, [1, 2])
    choices = {
        "stay": np.zeros_like(joint),
        "narrow": np.full_like(joint, 4),
        "whole": 4 * joint,
        "separate": 3 * where + heading,
    }
    future = held["loss"][:, :, :9, 32:].astype(float).mean(-1)
    path = held["travel"]
    xy = np.linalg.norm(held["error"][..., :2], axis=-1)
    angle = np.abs(held["error"][..., 2]) * 20.0
    at = (xy < 0.25 - 1.0e-8) & (angle < 5.0 - 1.0e-8)
    samples = np.random.default_rng(53873).integers(0, len(TEST), (6000, len(TEST)))

    def ci(y):
        means = y.mean(1)
        return [means.mean(), *np.quantile(means[samples].mean(1), [0.025, 0.975])]

    out = dict(fit=TRAIN, test=TEST)
    for case in [*NAMES, "pooled", "drift"]:
        ix = (
            slice(None)
            if case == "pooled"
            else (
                np.tile([False, True, True, True], 3)
                if case == "drift"
                else slice(NAMES.index(case), None, 4)
            )
        )
        out[case] = dict()

        def val(z, n):
            return np.take_along_axis(z, choices[n][..., None], axis=-1)[..., 0][:, ix]

        for method in choices:
            row = out[case][method] = {
                k: ci(val(y, method))
                for k, y in {"loss": future, "xy": xy, "path": path, "degrees": angle, "inside": at}.items()
            }
            row["actions"] = np.bincount(choices[method][:, ix].flatten(), minlength=9)
            for ref in ("stay", "whole"):
                row["loss_saved_over_" + ref] = ci(val(future, ref) - val(future, method))
                row["path_saved_over_" + ref] = ci(val(path, ref) - val(path, method))
        out[case]["ceiling"] = ci(at.any(-1)[:, ix])
        print(case)
        for name in ["stay", "whole", "separate"]:
            r = out[case][name]
            print(
                name,
                round(r["loss"][0], 6),
                round(r["path"][0], 4),
                round(r["inside"][0], 4),
                np.round(r["path_saved_over_whole"], 4),
                np.round(r["loss_saved_over_whole"], 6),
            )
    (HERE / "components.json").write_text(
        json.dumps(out, default=lambda a: a.tolist(), indent=1, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    record() if sys.argv[1] == "record" else report()
