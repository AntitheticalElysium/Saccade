"""The best motion prediction without seeing: the command, the eight before it and the last three motions, fitted on every recorded step of the
training mazes. The judge asks a model to know more about walls than this does.

    python blind.py PANEL.npz G [G ...]               # fits on raw batches G; writes PANEL's name + -blind.npz
"""
import sys
from pathlib import Path

import numpy as np
import torch

RAW = Path.home() / ".cache/saccade_runs/20261223_maze_judge/raw"


def done(cam, rot):
    f = -rot.reshape(-1, 3, 3)[:, :2, 2]
    f = f / np.linalg.norm(f, axis=1, keepdims=True)
    s, a, b = np.diff(cam[:, :2], axis=0), f[:-1], f[1:]
    return np.stack([(s * a).sum(1), a[:, 0] * s[:, 1] - a[:, 1] * s[:, 0], np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], (a * b).sum(1))], 1)


def main():
    p, X, Y = np.load(sys.argv[1]), [], []
    for g in map(int, sys.argv[2:]):
        raw = np.load(RAW / f"raw-{g:05d}.npz")
        for j in range(24):
            a, m = raw[f"{j}_action"], done(raw[f"{j}_cam"], raw[f"{j}_rot"])
            t = np.arange(8, len(a))
            X.append(np.concatenate([np.stack([a[t - k] for k in range(9)], 1), np.concatenate([m[t - k] for k in (1, 2, 3)], 1)], 1)), Y.append(m[t])
    X, Y = np.concatenate(X), np.concatenate(Y)
    past, n = p["move_past"], len(p["move_past"])
    ask = np.concatenate([np.tile(np.arange(6), n)[:, None], np.repeat(past, 6, 0)], 1)
    torch.set_num_threads(3), torch.manual_seed(0)
    code = lambda x: torch.cat([torch.nn.functional.one_hot(torch.as_tensor(x[:, :9], dtype=torch.long), 6).flatten(1).float(), torch.as_tensor(x[:, 9:], dtype=torch.float32)], 1)
    x, y, ask = code(X), torch.as_tensor(Y, dtype=torch.float32), code(ask)
    mean, std = y.mean(0), y.std(0)
    net = torch.nn.Sequential(torch.nn.Linear(x.shape[1], 256), torch.nn.SiLU(), torch.nn.Linear(256, 256), torch.nn.SiLU(), torch.nn.Linear(256, 3))
    opt = torch.optim.AdamW(net.parameters(), 1e-3)
    steps = 24 * (len(x) // 1024)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=steps)
    for i in range(steps):
        k = torch.randint(len(x), (1024,))
        loss = (net(x[k]) - (y[k] - mean) / std).square().mean()
        opt.zero_grad(), loss.backward(), opt.step(), plan.step()
    with torch.no_grad():
        out = (net(ask) * std + mean).double().numpy().reshape(n, 6, 3)
    err = np.abs(out[np.arange(n), p["move_recorded"]] - p["move_motion"][np.arange(n), p["move_recorded"]]).mean(0)
    print(f"fitted on {len(X)} steps; error on the recorded command of {n} moments: forward {100 * err[0]:.2f} cm, left {100 * err[1]:.2f} cm, turn {np.degrees(err[2]):.2f} degrees")
    np.savez_compressed(Path(sys.argv[1]).with_name(Path(sys.argv[1]).stem + "-blind.npz"), motion=out)


if __name__ == "__main__":
    main()
