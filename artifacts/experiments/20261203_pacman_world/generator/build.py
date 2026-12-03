"""The Pac-Man corpus (PLAN.md sections 1, 2, 5, 7): seeded games of Shaun Williams' arcade remake, a player mix,
collected by parallel headless workers (worker.js), packed into the support-v2 store format (torch shards of episodes,
read by artifacts/eda/replay.py-style code) with a manifest, and a coverage report.

    python build.py pilot | corpus N_EPISODES WORKERS
"""
import hashlib
import zlib
from concurrent.futures import ThreadPoolExecutor
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
TOOLS = Path(os.environ['PACMAN_TOOLS'])                # node_modules with playwright-core (scratch)
GAME = Path(os.environ['PACMAN_GAME'])                  # the remake's checkout (masonicGIT/pacman)
K = 2                                                   # arcade updates per frame: 30 frames per game second (PLAN 4)
H, W_ = 288, 224                                        # the arcade screen
MAX_FRAMES = 30_000
MIX = {'planner': 0.55, 'human': 0.30, 'walker': 0.15}      # the remake's own autoplay barely moves (pilot): dropped
CODEC = 'zlib6'                                         # per frame, lossless: 6.6 KB against 189 KB raw, 0.3 ms decode
GHOST = (200, 400, 800, 1600)
FRUIT = (100, 300, 500, 700, 1000, 2000, 3000, 5000)


def job(seed):
    """One episode's player and start level, drawn from its seed."""
    rng = np.random.default_rng([20261203, seed])
    kind = rng.choice(list(MIX), p=list(MIX.values()))
    params = {'smin': int(rng.integers(2, 6)), 'eps': float(rng.choice([0.0, 0.01, 0.03, 0.08])),
              'chase': int(rng.random() < 0.8), 'fruit': int(rng.random() < 0.8), 'react': 1, 'release': 0.0, 'wrong': 0.0}
    if kind == 'human':
        params.update(react=int(rng.integers(2, 5)), release=float(rng.choice([0.0, 0.02, 0.05])),
                      wrong=float(rng.choice([0.0, 0.01, 0.03])))
    level = 1 if rng.random() < 0.6 else int(rng.integers(2, 11))
    return {'seed': int(seed), 'start_level': level, 'player': str(kind), 'params': params, 'k': K,
            'max_frames': MAX_FRAMES}


def collect(seeds, out, workers, wait=True):
    """Run the workers in parallel on interleaved seeds; with wait, returns their exit codes when all finished."""
    out.mkdir(parents=True, exist_ok=True)
    procs = []
    for w in range(workers):
        jobs = [job(s) for s in seeds[w::workers]]
        f = out / f'jobs_{w}.json'
        f.write_text(json.dumps(jobs))
        procs.append(subprocess.Popen(['node', str(HERE / 'worker.js'), str(GAME), str(f), str(out)],
                                      env={**os.environ, 'TOOLS': str(TOOLS)}, stdout=open(out / f'worker_{w}.log', 'w'),
                                      stderr=subprocess.STDOUT))
    if not wait:
        return procs
    for p in procs:
        p.wait()
    return [p.returncode for p in procs]


def episode(path, pool=None):
    """A worker's episode as the store's fields: observations [T + 1, 288, 224, 3] uint8, actions_taken [T] (0 none,
    1 up, 2 left, 3 down, 4 right: the stick during the K updates after frame t), rewards [T] (the score's change),
    terminated [T] (game over at t + 1), truncated [T], and per frame lives, level and the game state (0 play,
    1 ready, 2 dying, 3 level cleared, 4 game over, 5 other)."""
    meta = json.loads(path.with_suffix('.json').read_text())
    rec = np.array(meta['records'], np.int64)
    frames = np.fromfile(path.with_suffix('.u8'), np.uint8).reshape(-1, H, W_, 3)
    assert len(frames) == len(rec), (path, len(frames), len(rec))
    T = len(rec) - 1
    over = rec[1:, 4] == 4
    seed = meta['job']['seed']
    h = int(hashlib.sha256(f'pacman:{seed}'.encode()).hexdigest(), 16) % 10
    obs = torch.from_numpy(frames) if pool is None else list(pool.map(lambda f: zlib.compress(f.tobytes(), 6), frames))
    return {'observations': obs, 'actions_taken': torch.from_numpy(rec[1:, 0]),
            'rewards': torch.from_numpy(np.diff(rec[:, 1]).astype(np.float32)), 'terminated': torch.from_numpy(over),
            'truncated': torch.from_numpy(np.arange(T) == T - 1) & ~torch.from_numpy(over),
            'lives': torch.from_numpy(rec[:, 2]), 'level': torch.from_numpy(rec[:, 3]),
            'game_state': torch.from_numpy(rec[:, 4]), 'split': 'train' if h < 8 else ('dev' if h == 8 else 'final'),
            'episode_id': f'pacman-{seed}', 'job': meta['job']}


def stats(ep):
    r, st, a = ep['rewards'].numpy(), ep['game_state'].numpy(), ep['actions_taken'].numpy()
    play = st[:-1] == 0
    score = np.cumsum(np.r_[0, r]).astype(np.int64)
    changed = np.flatnonzero(r != 0)
    digits = [sum(x != y for x, y in zip(f'{score[i]:06d}', f'{score[i + 1]:06d}')) for i in changed]
    rv = r[r > 0].astype(np.int64)
    return {'frames': len(st), 'play': int(play.sum()), 'score': int(score[-1]), 'deaths': int(((st[1:] == 2) & (st[:-1] != 2)).sum()),
            'clears': int(((st[1:] == 3) & (st[:-1] != 3)).sum()),
            'ghosts': int(np.isin(rv, GHOST).sum() + np.isin(rv - 10, GHOST).sum()),   # alone or with a dot
            'energizers': int(((rv % 100) == 50).sum()), 'fruit': int(np.isin(rv, FRUIT).sum() + np.isin(rv - 10, FRUIT).sum()),
            'score_changes_in_play': int((r[play] != 0).sum()), 'carries2': int(sum(d == 2 for d in digits)),
            'carries3plus': int(sum(d >= 3 for d in digits)), 'over': bool(ep['terminated'].any()),
            'actions': np.bincount(a, minlength=5).tolist(), 'states': np.bincount(st, minlength=6).tolist()}


def pack(raw, store, shard_frames=12_000):
    """Episodes -> torch shards of about shard_frames frames, a manifest, per-episode statistics."""
    store.mkdir(parents=True, exist_ok=True)
    paths = sorted(raw.glob('ep_*.u8'), key=lambda p: int(p.stem.split('_')[1]))
    shards, cur, n, rows = [], [], 0, []
    def flush():
        nonlocal cur, n
        if not cur:
            return
        name = f'shard-{len(shards):06d}.pt'
        torch.save({'episodes': cur}, store / name)
        shards.append({'file': name, 'episodes': len(cur), 'transitions': int(sum(len(e['actions_taken']) for e in cur))})
        cur, n = [], 0
    for p in paths:
        ep = episode(p)
        rows.append({'seed': ep['job']['seed'], 'player': ep['job']['player'], 'start_level': ep['job']['start_level'],
                     'split': ep['split'], **stats(ep)})
        cur.append(ep)
        n += len(ep['observations'])
        if n >= shard_frames:
            flush()
    flush()
    manifest = {'format': 'd4mj_episode_store_v1', 'kind': 'pacman_arcade_v1', 'complete': True, 'episodes': len(rows),
                'transitions': int(sum(s['transitions'] for s in shards)), 'shards': shards, 'k_updates_per_frame': K,
                'frame': [H, W_, 3], 'actions': ['none', 'up', 'left', 'down', 'right'], 'player_mix': MIX,
                'game': 'Shaun Williams, arcade Pac-Man remake (masonicGIT/pacman, GPL-3), Pac-Man mode, cutscenes skipped',
                'split_rule': 'sha256(pacman:seed) % 10: 0-7 train, 8 dev, 9 final'}
    (store / 'manifest.json').write_text(json.dumps(manifest, indent=1) + '\n')
    (store / 'episodes.json').write_text(json.dumps(rows) + '\n')
    return rows


def coverage(rows):
    out = {}
    for kind in ['all', *MIX]:
        rs = [r for r in rows if kind == 'all' or r['player'] == kind]
        if not rs:
            continue
        s = lambda k: int(sum(r[k] for r in rs))
        out[kind] = {'episodes': len(rs), 'frames': s('frames'), 'mean_score': round(float(np.mean([r['score'] for r in rs]))),
                     'max_score': max(r['score'] for r in rs), 'deaths': s('deaths'), 'level_clears': s('clears'),
                     'ghosts_eaten': s('ghosts'), 'energizers': s('energizers'), 'fruit': s('fruit'),
                     'score_change_rate_in_play': round(s('score_changes_in_play') / max(s('play'), 1), 3),
                     'carries2': s('carries2'), 'carries3plus': s('carries3plus'), 'games_over': sum(r['over'] for r in rs),
                     'state_shares': (np.sum([r['states'] for r in rs], 0) / s('frames')).round(3).tolist(),
                     'action_shares': (np.sum([r['actions'] for r in rs], 0) / max(s('frames') - len(rs), 1)).round(3).tolist()}
    return out


def corpus(n, workers, store=ROOT / 'artifacts/pacman_v1', shard_frames=20_000):
    """n episodes (seeds 0..n-1) packed as they finish: frames compressed per frame (CODEC), raw files deleted, shards
    of about shard_frames frames, then the manifest and coverage."""
    raw = HERE / 'run/corpus_raw'
    store.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    procs = collect(list(range(n)), raw, workers, wait=False)
    shards, cur, frames, rows, done = [], [], 0, [], set()
    def flush():
        nonlocal cur, frames
        if cur:
            name = f'shard-{len(shards):06d}.pt'
            torch.save({'episodes': cur, 'codec': CODEC}, store / name)
            shards.append({'file': name, 'episodes': len(cur), 'transitions': int(sum(len(e['actions_taken']) for e in cur))})
        cur, frames = [], 0
    with ThreadPoolExecutor(6) as pool:
        while True:
            alive = any(p.poll() is None for p in procs)
            for meta in sorted(raw.glob('ep_*.json')):
                if meta in done:
                    continue
                path = meta.with_suffix('.u8')
                ep = episode(path, pool)
                rows.append({'seed': ep['job']['seed'], 'player': ep['job']['player'], 'start_level': ep['job']['start_level'],
                             'split': ep['split'], **stats({**ep, 'observations': None})})
                cur.append(ep)
                frames += len(ep['observations'])
                path.unlink(), meta.unlink()
                done.add(meta)
                if frames >= shard_frames:
                    flush()
                    print(f'{time.time() - t0:.0f} s: {len(rows)} episodes, {sum(r["frames"] for r in rows)} frames', flush=True)
            if not alive and not list(raw.glob('ep_*.json')):
                break
            time.sleep(2)
    flush()
    manifest = {'format': 'd4mj_episode_store_v1', 'kind': 'pacman_arcade_v1', 'complete': True, 'episodes': len(rows),
                'transitions': int(sum(s['transitions'] for s in shards)), 'shards': shards, 'codec': CODEC,
                'k_updates_per_frame': K, 'frame': [H, W_, 3], 'actions': ['none', 'up', 'left', 'down', 'right'],
                'player_mix': MIX, 'worker_exit_codes': [p.returncode for p in procs], 'seconds': round(time.time() - t0),
                'game': 'Shaun Williams, arcade Pac-Man remake (masonicGIT/pacman, GPL-3), Pac-Man mode, cutscenes skipped',
                'split_rule': 'sha256(pacman:seed) % 10: 0-7 train, 8 dev, 9 final'}
    (store / 'manifest.json').write_text(json.dumps(manifest, indent=1) + '\n')
    (store / 'episodes.json').write_text(json.dumps(rows) + '\n')
    report = {'seconds': manifest['seconds'], 'frames': int(sum(r['frames'] for r in rows)), 'coverage': coverage(rows)}
    (HERE / 'run/corpus.json').write_text(json.dumps(report, indent=1) + '\n')
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'pilot':                                   # 24 episodes: speed, storage, coverage
        raw, store = HERE / 'run/pilot_raw', HERE / 'run/pilot_store'
        t0 = time.time()
        codes = collect(list(range(1000, 1024)), raw, 8)
        t1 = time.time()
        rows = pack(raw, store)
        report = {'worker_exit_codes': codes, 'collect_seconds': round(t1 - t0, 1), 'pack_seconds': round(time.time() - t1, 1),
                  'frames': int(sum(r['frames'] for r in rows)), 'coverage': coverage(rows)}
        report['frames_per_second'] = round(report['frames'] / report['collect_seconds'])
        (HERE / 'run/pilot.json').write_text(json.dumps(report, indent=1) + '\n')
        print(json.dumps(report, indent=1))
    elif mode == 'corpus':
        corpus(int(sys.argv[2]), int(sys.argv[3]))
