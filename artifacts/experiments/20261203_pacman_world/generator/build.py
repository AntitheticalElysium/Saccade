"""The Pac-Man corpus (PLAN.md sections 1, 2, 5, 7): seeded games of Shaun Williams' arcade remake, a player mix,
collected by parallel headless workers (worker.js), packed into the support-v2 store format (torch shards of episodes,
read by artifacts/eda/replay.py-style code) with a manifest, and a coverage report.

    python build.py pilot | corpus N_EPISODES WORKERS | corpus_v2 N_EPISODES WORKERS | repack | sensor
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
CODEC = 'zlib6_packed'                                  # per frame, lossless: 6.6 KB against 189 KB raw, 0.3 ms decode; an
                                                        # episode's frames concatenated into one uint8 tensor + offsets, so
                                                        # torch.load(mmap=True) maps them (a list of bytes cost 0.36 GiB RSS
                                                        # per 0.22 GiB shard: the whole corpus ~23 GiB of a 31 GiB host)
V2 = {'k': 6, 'ahead': 2, 'mix': {'planner': 0.45, 'human': 0.40, 'walker': 0.15}, 'max_frames': 10_000}
                                                        # corpus v2 (20261204_pacman_corpus_v2/PLAN.md, the user 12-04): 6
                                                        # updates per frame, players pressing the next turn 2 tiles ahead,
                                                        # v1's game time per episode, seeds from 10,000
GHOST = (200, 400, 800, 1600)
FRUIT = (100, 300, 500, 700, 1000, 2000, 3000, 5000)


def job(seed, k=K, ahead=0, mix=MIX, max_frames=MAX_FRAMES):
    """One episode's player and start level, drawn from its seed (v1 by default)."""
    rng = np.random.default_rng([20261203, seed])
    kind = rng.choice(list(mix), p=list(mix.values()))
    params = {'smin': int(rng.integers(2, 6)), 'eps': float(rng.choice([0.0, 0.01, 0.03, 0.08])),
              'chase': int(rng.random() < 0.8), 'fruit': int(rng.random() < 0.8), 'react': 1, 'release': 0.0, 'wrong': 0.0}
    if kind == 'human':
        params.update(react=int(rng.integers(2, 5)), release=float(rng.choice([0.0, 0.02, 0.05])),
                      wrong=float(rng.choice([0.0, 0.01, 0.03])))
    level = 1 if rng.random() < 0.6 else int(rng.integers(2, 11))
    if ahead:
        params['ahead'] = ahead
    return {'seed': int(seed), 'start_level': level, 'player': str(kind), 'params': params, 'k': k,
            'max_frames': max_frames}


def collect(seeds, out, workers, wait=True, **jobkw):
    """Run the workers in parallel on interleaved seeds; with wait, returns their exit codes when all finished."""
    out.mkdir(parents=True, exist_ok=True)
    procs = []
    for w in range(workers):
        jobs = [job(s, **jobkw) for s in seeds[w::workers]]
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
    obs = torch.from_numpy(frames) if pool is None else packed(list(pool.map(lambda f: zlib.compress(f.tobytes(), 6), frames)))
    return {**({'observations': obs} if pool is None else obs), 'actions_taken': torch.from_numpy(rec[1:, 0]),
            'rewards': torch.from_numpy(np.diff(rec[:, 1]).astype(np.float32)), 'terminated': torch.from_numpy(over),
            'truncated': torch.from_numpy(np.arange(T) == T - 1) & ~torch.from_numpy(over),
            'lives': torch.from_numpy(rec[:, 2]), 'level': torch.from_numpy(rec[:, 3]),
            'game_state': torch.from_numpy(rec[:, 4]), 'split': 'train' if h < 8 else ('dev' if h == 8 else 'final'),
            'episode_id': f'pacman-{seed}', 'job': meta['job']}


def packed(z):
    """Compressed frames (bytes) -> {observations: their concatenation as uint8, frame_offsets [T + 2]}."""
    return {'observations': torch.frombuffer(bytearray(b''.join(z)), dtype=torch.uint8),
            'frame_offsets': torch.from_numpy(np.r_[0, np.cumsum([len(x) for x in z])].astype(np.int64))}


def repack(store=ROOT / 'artifacts/pacman_v1'):
    """The 12-03 corpus (frames as lists of bytes) to CODEC, shard by shard in place: each new shard is written,
    reloaded and checked byte for byte against the old one (every frame's compressed bytes and the other fields)
    before it replaces it; then the manifest's codec."""
    man = json.loads((store / 'manifest.json').read_text())
    for sh in man['shards']:
        old = torch.load(store / sh['file'], weights_only=False)
        if 'frame_offsets' in old['episodes'][0]:
            continue
        new = {'episodes': [{**{k: v for k, v in e.items() if k != 'observations'}, **packed(e['observations'])}
                            for e in old['episodes']], 'codec': CODEC}
        tmp = store / (sh['file'] + '.tmp')
        torch.save(new, tmp)
        back = torch.load(tmp, weights_only=False, mmap=True)
        for a, b in zip(old['episodes'], back['episodes']):
            z, at = b['observations'].numpy(), b['frame_offsets'].numpy()
            assert len(at) == len(a['observations']) + 1 and all(z[at[t]:at[t + 1]].tobytes() == x for t, x in enumerate(a['observations']))
            assert all(torch.equal(a[k], b[k]) if torch.is_tensor(a[k]) else a[k] == b[k] for k in a if k != 'observations')
        os.replace(tmp, store / sh['file'])
        print(sh['file'], 'packed', flush=True)
    man['codec'] = CODEC
    (store / 'manifest.json').write_text(json.dumps(man, indent=1) + '\n')


def sensor(store=ROOT / 'artifacts/pacman_v1'):
    """The place memory's motion sensor for a fixed camera (AP1-P PLAN): the S0 label files saccade.data.position
    reads (ep_shard, ep_slot, ep_T, s_pos), with every displacement zero. TRAIN (monitor included) and the rest."""
    man, rows = json.loads((store / 'manifest.json').read_text()), {'train': [], 'dev': []}
    for i, sh in enumerate(man['shards']):
        for j, e in enumerate(torch.load(store / sh['file'], weights_only=False, mmap=True)['episodes']):
            rows['train' if e['split'] == 'train' else 'dev'].append((i, j, len(e['actions_taken'])))
    (store / 'sensor').mkdir(exist_ok=True)
    for name, r in rows.items():
        a = np.array(r, np.int64).reshape(-1, 3)
        np.savez(store / 'sensor' / f's0_{name}_labels.npz', ep_shard=a[:, 0], ep_slot=a[:, 1], ep_T=a[:, 2],
                 s_pos=np.zeros((int((a[:, 2] + 1).sum()), 2), np.int64))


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


def corpus(n, workers, store=ROOT / 'artifacts/pacman_v1', shard_frames=20_000, first_seed=0, name='v1', **jobkw):
    """n episodes (seeds first_seed..) packed as they finish: frames compressed per frame (CODEC), raw files deleted,
    shards of about shard_frames frames, then the manifest and coverage. jobkw: job()'s settings (v1 by default)."""
    raw = HERE / ('run/corpus_raw' if name == 'v1' else f'run/corpus_{name}_raw')
    store.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    shards, cur, frames, rows, done = [], [], 0, [], set()
    for f in sorted(store.glob('shard-*.pt')):                           # resume: the packed shards stay, their seeds
        eps_ = torch.load(f, weights_only=False, mmap=True)['episodes']  # are not run again
        shards.append({'file': f.name, 'episodes': len(eps_), 'transitions': int(sum(len(e['actions_taken']) for e in eps_))})
        rows += [{'seed': e['job']['seed'], 'player': e['job']['player'], 'start_level': e['job']['start_level'],
                  'split': e['split'], **stats({**e, 'observations': None})} for e in eps_]
    for p in raw.glob('ep_*'):                                           # unpacked games, partial or whole: their seeds
        p.unlink()                                                       # run again (12-04: kept whole ones were packed
                                                                         # and run again, the loop never ended)
    packed_seeds = {r['seed'] for r in rows}
    procs = collect([s for s in range(first_seed, first_seed + n) if s not in packed_seeds], raw, workers, wait=False, **jobkw)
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
            for meta in sorted(raw.glob('ep_*.json')):                   # whole: worker.js renames the .u8, then the .json
                assert meta not in done, f'{meta}: packed already, written again'
                path = meta.with_suffix('.u8')
                ep = episode(path, pool)
                rows.append({'seed': ep['job']['seed'], 'player': ep['job']['player'], 'start_level': ep['job']['start_level'],
                             'split': ep['split'], **stats({**ep, 'observations': None})})
                cur.append(ep)
                frames += len(ep['lives'])
                path.unlink(), meta.unlink()
                done.add(meta)
                if frames >= shard_frames:
                    flush()
                    print(f'{time.time() - t0:.0f} s: {len(rows)} episodes, {sum(r["frames"] for r in rows)} frames', flush=True)
            if not alive and not list(raw.glob('ep_*.json')):
                break
            time.sleep(2)
    flush()
    manifest = {'format': 'd4mj_episode_store_v1', 'kind': f'pacman_arcade_{name}', 'complete': True, 'episodes': len(rows),
                'transitions': int(sum(s['transitions'] for s in shards)), 'shards': shards, 'codec': CODEC,
                'k_updates_per_frame': jobkw.get('k', K), 'frame': [H, W_, 3], 'actions': ['none', 'up', 'left', 'down', 'right'],
                'player_mix': jobkw.get('mix', MIX), 'lookahead_tiles': jobkw.get('ahead', 0), 'seeds': [first_seed, first_seed + n],
                'remake_commit': subprocess.run(['git', '-C', str(GAME), 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip(),
                'worker_exit_codes': [p.returncode for p in procs], 'seconds': round(time.time() - t0),
                'game': 'Shaun Williams, arcade Pac-Man remake (masonicGIT/pacman, GPL-3), Pac-Man mode, cutscenes skipped',
                'split_rule': 'sha256(pacman:seed) % 10: 0-7 train, 8 dev, 9 final'}
    (store / 'manifest.json').write_text(json.dumps(manifest, indent=1) + '\n')
    (store / 'episodes.json').write_text(json.dumps(rows) + '\n')
    report = {'seconds': manifest['seconds'], 'frames': int(sum(r['frames'] for r in rows)), 'coverage': coverage(rows)}
    (HERE / ('run/corpus.json' if name == 'v1' else f'run/corpus_{name}.json')).write_text(json.dumps(report, indent=1) + '\n')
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
    elif mode == 'corpus_v2':                             # 20261204_pacman_corpus_v2/PLAN.md
        corpus(int(sys.argv[2]), int(sys.argv[3]), store=ROOT / 'artifacts/pacman_v2', first_seed=10_000, name='v2', **V2)
    elif mode == 'repack':                                # the 12-03 corpus to CODEC (AP1-P: host memory)
        repack()
    elif mode == 'sensor':                                # the fixed camera's motion sensor (AP1-P)
        sensor()
