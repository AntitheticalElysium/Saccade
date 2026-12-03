"""Candidate looks and what Saccade's senses keep (python -I sheet.py CANDIDATES OUT). Frames: the authors' published
screenshots (cropped to the game) and live ALE Ms. Pac-Man frames from the project's ale-py."""
import sys
from pathlib import Path

import cv2
import gymnasium as gym
import ale_py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from senses import panel  # noqa: E402

C, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
rgb = lambda p: cv2.cvtColor(cv2.imread(str(C / p)), cv2.COLOR_BGR2RGB)


def ale_frame():
    gym.register_envs(ale_py)
    env = gym.make('ALE/MsPacman-v5', frameskip=4, repeat_action_probability=0.0)
    obs, _ = env.reset(seed=3)
    rng = np.random.default_rng(3)
    for _ in range(160):
        obs, *_ = env.step(int(rng.integers(env.action_space.n)))
    env.close()
    return obs


CANDIDATES = {
    'arcade_pacman': ('Arcade Pac-Man (Shaun Williams remake, GPL-3)', rgb('masonicGIT_pacman/shots/pac.png')),
    'arcade_mspacman': ('Arcade Ms. Pac-Man (Ms. Pac-Man vs Ghosts framework)', rgb('medovina_MsPacMan-vs-Ghosts-AI/mspac.png')[37:]),
    'procedural': ('Procedural mazes (Cookie-Man, same remake)', rgb('masonicGIT_pacman/shots/procedural.png')[133:468, 8:312]),
    'pacman_3d': ('Pac-Man 3D (armin-reichert JavaFX, MIT)', rgb('armin-reichert_pacman-javafx/doc/pacman-playscene.png')[23:]),
    'tengen_2d': ('Ms. Pac-Man Tengen 2D (same JavaFX remake)', rgb('javafx_doc/doc/tengen/screenshots/strange-maze-level-8.png')[31:]),
    'atari5200': ('Atari 5200 Pac-Man translation (fborbon)', rgb('fborbon_pacman-dqn-player/screenshots/03_frightened_ghosts.png')),
    'ale_mspacman': ('ALE Ms. Pac-Man (licensed ROM, live)', ale_frame()),
}

H = 420
tiles = []
for key, (title, img) in CANDIDATES.items():
    w = int(img.shape[1] * H / img.shape[0])
    t = cv2.resize(img, (w, H), interpolation=cv2.INTER_AREA)
    t = np.pad(t, ((34, 8), (8, 8), (0, 0)))
    cv2.putText(t, title, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    tiles.append(t)
    rows = []
    for S in (126, 189, 252):
        p = panel(img, S, show=300)
        p = np.pad(p, ((30, 6), (0, 0), (0, 0)), constant_values=255)
        cv2.putText(p, f'{S} x {S} frame ({S // 9} px cells) | periphery 3 x 3 per cell | centre glimpse', (6, 21),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
        rows.append(p)
    cv2.imwrite(str(OUT / f'senses_{key}.png'), cv2.cvtColor(np.concatenate(rows, 0), cv2.COLOR_RGB2BGR))
keys = list(CANDIDATES)
pick = lambda names: [tiles[keys.index(n)] for n in names]
row1, row2 = pick(['arcade_pacman', 'arcade_mspacman', 'procedural', 'tengen_2d']), pick(['pacman_3d', 'ale_mspacman', 'atari5200'])
wid = lambda r: sum(x.shape[1] for x in r)
W = max(wid(row1), wid(row2))
line = lambda r: np.pad(np.concatenate(r, 1), ((0, 0), (0, W - wid(r)), (0, 0)))
cv2.imwrite(str(OUT / 'looks.png'), cv2.cvtColor(np.concatenate([line(row1), line(row2)], 0), cv2.COLOR_RGB2BGR))
print('wrote', sorted(p.name for p in OUT.iterdir()))
