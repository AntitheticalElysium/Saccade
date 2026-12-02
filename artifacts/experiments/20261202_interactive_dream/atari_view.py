"""What Atari games look like through Saccade's senses: the 63 x 63 frame, the periphery (each 7 x 7 cell pooled to the
configured 3 x 3 acuity and rounded, as model.Perception does) and the 21 x 21 full-resolution crop. CPU only."""
import sys
from pathlib import Path

import ale_py
import cv2
import gymnasium as gym
import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
OUT = HERE / 'run'
GAMES = ('MsPacman', 'Pacman', 'SpaceInvaders', 'Breakout', 'Pong', 'Freeway')


def periphery_view(f63, acuity=3):
    cells = torch.as_tensor(f63).reshape(9, 7, 9, 7, 3).permute(0, 2, 4, 1, 3).reshape(-1, 3, 7, 7).float()
    pooled = torch.round(F.adaptive_avg_pool2d(cells, acuity))
    up = F.interpolate(pooled, size=7, mode='nearest')
    return up.reshape(9, 9, 3, 7, 7).permute(0, 3, 1, 4, 2).reshape(63, 63, 3).byte().numpy()


def frames(game, steps=(120, 240, 400), seed=0):
    gym.register_envs(ale_py)
    env = gym.make(f'ALE/{game}-v5', frameskip=4, repeat_action_probability=0.0)
    obs, _ = env.reset(seed=seed)
    rng, out = np.random.default_rng(seed), []
    for t in range(max(steps) + 1):
        if t in steps:
            out.append(obs.copy())
        obs, r, term, trunc, _ = env.step(int(rng.integers(env.action_space.n)))
        if term or trunc:
            obs, _ = env.reset()
    env.close()
    return out


def panel(raw):
    f63 = cv2.resize(raw, (63, 63), interpolation=cv2.INTER_AREA)
    per = periphery_view(f63)
    fov = np.zeros_like(f63)
    fov[21:42, 21:42] = f63[21:42, 21:42]                               # the centre window, full resolution
    big = lambda x: cv2.resize(x, (252, 252), interpolation=cv2.INTER_NEAREST)
    src = cv2.resize(raw, (int(252 * raw.shape[1] / raw.shape[0]), 252), interpolation=cv2.INTER_NEAREST)
    gap = np.full((252, 6, 3), 255, np.uint8)
    return np.concatenate([src, gap, big(f63), gap, big(per), gap, big(fov)], 1)


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    for game in (sys.argv[1:] or GAMES):
        rows = [panel(f) for f in frames(game)]
        w = max(r.shape[1] for r in rows)
        rows = [np.pad(r, ((0, 6), (0, w - r.shape[1]), (0, 0)), constant_values=255) for r in rows]
        cv2.imwrite(str(OUT / f'atari_{game}.png'), cv2.cvtColor(np.concatenate(rows, 0), cv2.COLOR_RGB2BGR))
        print('wrote', OUT / f'atari_{game}.png')
