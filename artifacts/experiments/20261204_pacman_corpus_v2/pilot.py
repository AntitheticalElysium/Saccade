"""Corpus v2 scoping pilot (the user, 12-04: scope the corpus: speed the game up, more transitions and events, more
action coverage). The world test (20261204_ap1p_world_test) found the world draws Pac-Man's turns at random: the key
carries 0.32 bits per transition here against 1.41 in Craftax.

  reproduce  one v1 game (seed 0: k = 2, no lookahead) regenerated with the re-fetched remake (masonicGIT/pacman at
             7407174c, in ~/.cache/saccade-pacman) and compared byte for byte with the corpus
  pilot K    16 games at k updates per frame with the players' lookahead (worker.js `ahead`, 2 tiles), v1's player mix,
             capped at 4,000 frames: collection speed, the key's bits per transition, motion per frame, events per
             1,000 play frames and per game minute, score per game minute (competence), by player

    python -m artifacts.experiments.20261204_pacman_corpus_v2.pilot reproduce | pilot K
"""
import json
import os
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CACHE = Path.home() / '.cache' / 'saccade-pacman'
os.environ.setdefault('PACMAN_TOOLS', str(CACHE / 'tools'))
os.environ.setdefault('PACMAN_GAME', str(CACHE / 'game'))
sys.path.insert(0, str(ROOT / 'artifacts/experiments/20261203_pacman_world/generator'))
import build as B                                                        # noqa: E402

GEN = ROOT / 'artifacts/experiments/20261203_pacman_world/generator'
RUN = HERE / 'run'


def collect(jobs, out, workers=8):
    out.mkdir(parents=True, exist_ok=True)
    procs = []
    for w in range(workers):
        f = out / f'jobs_{w}.json'
        f.write_text(json.dumps(jobs[w::workers]))
        procs.append(subprocess.Popen(['node', str(GEN / 'worker.js'), str(B.GAME), str(f), str(out)],
                                      env={**os.environ, 'TOOLS': str(B.TOOLS)}, stdout=open(out / f'worker_{w}.log', 'w'),
                                      stderr=subprocess.STDOUT))
    for p in procs:
        p.wait()
    return [p.returncode for p in procs]


def reproduce():
    import torch
    out = RUN / 'reproduce'
    t0 = time.time()
    codes = collect([B.job(0)], out, workers=1)
    ep = B.episode(out / 'ep_0.u8')
    man = json.loads((ROOT / 'artifacts/pacman_v1/manifest.json').read_text())
    sys.path.insert(0, str(ROOT))
    from saccade import data as D
    import importlib
    cfg = importlib.import_module('artifacts.experiments.20261203_ap1_pacman.train').recipe()
    S = D.load_split(cfg)
    ref = next(e for s in S.values() for e in s if e.key == 'pacman-0')
    n = min(ref.T + 1, len(ep['observations']))
    old = D.frames_of(ref, 0, n - 1)[:, :, 32:256]
    new = ep['observations'][:n].numpy()
    f = D.episode_fields(ref)
    res = {'worker_exit_codes': codes, 'seconds': round(time.time() - t0, 1), 'frames_compared': int(n),
           'frames_equal': int((old == new).all((1, 2, 3)).sum()), 'lengths': [int(ref.T + 1), len(ep['observations'])],
           'actions_equal': bool(torch.equal(f['actions_taken'][:n - 1], ep['actions_taken'][:n - 1])),
           'remake_commit': subprocess.run(['git', '-C', str(B.GAME), 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()}
    (RUN / 'reproduce.json').write_text(json.dumps(res, indent=1) + '\n')
    print(json.dumps(res), flush=True)


def mi(x, a, y):
    n = len(x)
    c, cxa, cxy, cx = Counter(zip(x, a, y)), Counter(zip(x, a)), Counter(zip(x, y)), Counter(x)
    return sum(v / n * np.log2(v * cx[k[0]] / (cxa[k[:2]] * cxy[(k[0], k[2])])) for k, v in c.items())


def pilot(k):
    sys.path.insert(0, str(ROOT))
    import importlib
    J = importlib.import_module('artifacts.experiments.20261204_ap1p_world_test.judge')
    jobs = []
    for seed in range(5000, 5016):
        j = B.job(seed)
        j.update(k=k, max_frames=4000)
        j['params']['ahead'] = 2
        jobs.append(j)
    out = RUN / f'pilot_k{k}'
    t0 = time.time()
    codes = collect(jobs, out)
    secs = time.time() - t0
    rows, info = defaultdict(Counter), defaultdict(lambda: ([], [], []))
    frames_total = 0
    for j in jobs:
        ep = B.episode(out / f'ep_{j["seed"]}.u8')
        kind = j['player']
        obs = ep['observations'].numpy()
        frames_total += len(obs)
        st, a, r = ep['game_state'].numpy(), ep['actions_taken'].numpy(), ep['rewards'].numpy()
        play = st[:-1] == 0
        c = rows[kind]
        c['games'] += 1
        c['play'] += int(play.sum())
        c['deaths'] += int(((st[1:] == 2) & (st[:-1] != 2)).sum())
        c['clears'] += int(((st[1:] == 3) & (st[:-1] != 3)).sum())
        c['ghosts'] += int(np.isin(r.astype(int), (200, 400, 800, 1600, 210, 410, 810, 1610)).sum())
        c['score'] += int(r.sum())
        c['key_changes'] += int((a[1:][play[1:]] != a[:-1][play[1:]]).sum())
        pos = np.array([J.pacman(np.pad(f, ((0, 0), (32, 32), (0, 0)))) or (np.nan, np.nan, 0) for f in obs])[:, :2]
        step = np.hypot(*(pos[1:] - pos[:-1]).T)
        c['speed_sum'] += float(np.nansum(step[play & (step < 40)]))
        c['speed_n'] += int((play & (step < 40) & np.isfinite(step)).sum())
        def dirof(d):
            if not np.isfinite(d).all() or np.abs(d).max() > 12 * k:
                return None
            if np.abs(d).max() < 0.75 * k:
                return 0
            return (1 if d[1] < 0 else 3) if abs(d[1]) > abs(d[0]) else (2 if d[0] < 0 else 4)
        dirs = [None] + [dirof(pos[t + 1] - pos[t - 1]) for t in range(1, len(pos) - 1)] + [None]
        X, K, Y = info[kind]
        for t in range(1, len(pos) - 2):
            if st[t] == 0 and st[t + 1] == 0 and dirs[t] is not None and dirs[t + 1] is not None:
                X.append(dirs[t]), K.append(int(a[t])), Y.append(dirs[t + 1])
    out_ = {'k': k, 'worker_exit_codes': codes, 'seconds': round(secs, 1), 'frames': frames_total,
            'frames_per_second': round(frames_total / secs, 1), 'by_player': {}}
    allX, allK, allY = [], [], []
    for kind, c in rows.items():
        X, K, Y = info[kind]
        allX += X
        allK += K
        allY += Y
        minutes = c['play'] * k / 60 / 60                               # play frames x updates per frame / 60 Hz
        out_['by_player'][kind] = {'games': c['games'], 'play_frames': c['play'], 'bits_key_per_transition': round(float(mi(X, K, Y)), 3),
                                   'px_per_frame': round(c['speed_sum'] / max(c['speed_n'], 1), 2),
                                   'deaths_per_1000_play': round(1000 * c['deaths'] / c['play'], 2),
                                   'deaths_per_game_minute': round(c['deaths'] / minutes, 2), 'clears': c['clears'],
                                   'ghosts_per_game_minute': round(c['ghosts'] / minutes, 2),
                                   'score_per_game_minute': round(c['score'] / minutes), 'key_changes_per_1000_play': round(1000 * c['key_changes'] / c['play'], 1)}
    out_['bits_key_per_transition_all'] = round(float(mi(allX, allK, allY)), 3)
    (RUN / f'pilot_k{k}.json').write_text(json.dumps(out_, indent=1) + '\n')
    print(json.dumps(out_, indent=1), flush=True)


if __name__ == '__main__':
    reproduce() if sys.argv[1] == 'reproduce' else pilot(int(sys.argv[2]))
