"""The judge's readings (judge.py) on every arm of dream.py and on the real frames of the same games and windows.

    python -m artifacts.experiments.20261204_ap1p_world_test.analyse features ARM...   (real_start, real_mid too)
    python -m artifacts.experiments.20261204_ap1p_world_test.analyse report
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from saccade import data as D
from . import judge as J

HERE = Path(__file__).resolve().parent
RUN = HERE / 'run'
REAL = {'real_start': 'open_start', 'real_mid': 'open_mid'}          # the real frames of that arm's games and window
BIN = 256


def cfg():
    import importlib
    return importlib.import_module('artifacts.experiments.20261203_ap1_pacman.train').recipe()


def arm_frames(arm, i):
    return np.asarray(np.load(RUN / f'{arm}.npy', mmap_mode='r')[i])


def job(args):
    arm, i = args
    ref = dict(np.load(RUN / 'reference.npz'))
    if arm in REAL:
        a = np.load(RUN / f'{REAL[arm]}.npz')
        e, s = a['games'][i]
        eps = D.load_split(cfg())['dev']
        frames = D.frames_of(eps[e], s, s + a['key'].shape[1] - 1)
    else:
        frames = arm_frames(arm, i)
    return J.features(frames, ref)


def features(arms):
    with Pool(8) as pool:
        for arm in arms:
            n = len(np.load(RUN / f'{REAL.get(arm, arm)}.npz')['games'])
            rows = pool.map(job, [(arm, i) for i in range(n)])
            np.savez(RUN / f'feat_{arm}.npz', **{k: np.stack([r[k] for r in rows]) for k in rows[0]})
            print(arm, 'features', flush=True)


# ---- readings ----

def tracked(p, blink=16):
    """Pellet states [T, 244] -> present [T, 244]: a covered spot keeps its last seen state; an energizer counts as
    present when seen present within the last `blink` frames (they blink in play)."""
    out = np.zeros(p.shape, bool)
    last = p[0] == 1
    seen = np.full(p.shape[1], -10 ** 6)
    for t in range(len(p)):
        last = np.where(p[t] == -1, last, p[t] == 1)
        seen = np.where(p[t] == 1, t, seen)
        out[t] = last
        out[t, 240:] = t - seen[240:] < blink
    return out


def eat_events(present):
    """(frame, pellet) where a dot goes from present (>= 4 frames) to absent (>= 4 frames); and returns (frame, count)
    of dots coming back present after >= 8 frames absent (a mass return of >= 100 within 30 frames is a new level)."""
    d = present[:, :240].astype(np.int8)
    eats, backs = [], []
    for k in range(240):
        x = d[:, k]
        ch = np.flatnonzero(np.diff(x)) + 1
        bounds = np.r_[0, ch, len(x)]
        for j in range(1, len(bounds) - 1):
            before, after = bounds[j] - bounds[j - 1], bounds[j + 1] - bounds[j]
            if x[bounds[j]] == 0 and before >= 4 and after >= 4:
                eats.append((bounds[j], k))
            if x[bounds[j]] == 1 and before >= 8 and after >= 8:
                backs.append((bounds[j], k))
    backs = np.array(backs, np.int64).reshape(-1, 2)
    mass = np.zeros(len(backs), bool)
    for j, (t, _) in enumerate(backs):
        mass[j] = (np.abs(backs[:, 0] - t) <= 30).sum() >= 100
    return np.array(sorted(eats), np.int64).reshape(-1, 2), backs[~mass], int(len(set(backs[mass, 0] // 30)))


def jump(eats):
    """Tile distance from each eaten dot to the previous one eaten within 30 frames (the tunnel row wraps)."""
    out = []
    for (t0, k0), (t1, k1) in zip(eats[:-1], eats[1:]):
        if t1 - t0 <= 30:
            (r0, c0), (r1, c1) = J.DOTS[k0], J.DOTS[k1]
            dc = abs(c1 - c0)
            out.append(abs(r1 - r0) + (min(dc, 28 - dc) if r0 == r1 == J.TUNNEL_ROW else dc))
    return np.array(out)


def smooth(x, w=31):
    """Running median over w frames along the last axis (edges padded with the end values)."""
    p = np.pad(x, [(0, 0)] * (x.ndim - 1) + [(w // 2, w // 2)], mode='edge')
    return np.median(np.lib.stride_tricks.sliding_window_view(p, w, axis=-1), -1)


def jaccard(a, b):
    """Eaten-dot sets (tracked presence [B, T, 244]) -> Jaccard [B, T] (1 when both are empty)."""
    ea, eb = ~a[..., :240], ~b[..., :240]
    inter, union = (ea & eb).sum(-1), (ea | eb).sum(-1)
    return np.where(union > 0, inter / np.maximum(union, 1), 1.0)


def bins(x, H):
    return [float(np.nanmean(x[:, a:a + BIN])) for a in range(0, H, BIN)]


def window_hits(blob_xy, looks):
    """[B, T, 4, 3] blobs, looks [B, T, 2] -> any blob centre inside the window [B, T]."""
    B, T = looks.shape[:2]
    inside = J.in_window(blob_xy[..., :2].reshape(B * T, 4, 2), looks.reshape(B * T, 2)).reshape(B, T, 4)
    return inside.any(-1)


def matched(a, b, tol):
    """Blob a [.., 3] (largest) within tol px of b's largest [.., 3]."""
    return np.hypot(a[..., 0] - b[..., 0], a[..., 1] - b[..., 1]) <= tol


def report():
    F = {k: dict(np.load(RUN / f'feat_{k}.npz')) for k in ('real_start', 'replay', 'open_start', 'real_mid', 'open_mid')
         if (RUN / f'feat_{k}.npz').exists()}
    A = {k: dict(np.load(RUN / f'{k}.npz')) for k in ('replay', 'open_start', 'open_mid') if (RUN / f'{k}.npz').exists()}
    eps = D.load_split(cfg())['dev']
    looks = {k: np.stack([a['look_r'], a['look_c']], -1) for k, a in A.items()}
    out = {}
    for name, f in F.items():
        H = f['ready'].shape[1]
        lk = looks[{'real_start': 'open_start', 'real_mid': 'open_mid'}.get(name, name)]
        pres = np.stack([tracked(p) for p in f['pellets']])
        ev = [eat_events(p) for p in pres]
        jumps = np.concatenate([jump(e[0]) for e in ev] or [np.zeros(0)])
        row = {
            'ready_share': bins(f['ready'].astype(float), H),
            'wall_err': bins(f['wall_err'], H),
            'dots_present': bins(pres[:, :, :240].sum(-1).astype(float), H),
            'eats_per_1000': 1000 * sum(len(e[0]) for e in ev) / (pres.shape[0] * H),
            'eat_jump_gt3': float((jumps > 3).mean()) if len(jumps) else None,
            'returns_per_1000': 1000 * sum(len(e[1]) for e in ev) / (pres.shape[0] * H),
            'new_levels': int(sum(e[2] for e in ev)),
            'lives_changes': {'down': int((np.diff(smooth(f['lives'].astype(float)), axis=1) < 0).sum()),
                              'up': int((np.diff(smooth(f['lives'].astype(float)), axis=1) > 0).sum())},
            'pacman_found': bins(np.isfinite(f['pacman'][..., 0, 0]).astype(float), H),
        }
        for k in J.SPRITES:
            row['window_' + k] = bins(window_hits(f[k], lk).astype(float), H)
            row['found_' + k] = bins(np.isfinite(f[k][..., 0, 0]).astype(float), H)
        if name in ('real_start', 'real_mid'):
            tr = [J.truth(D.episode_fields(eps[e])) for e, _ in A[REAL[name]]['games']]
            s0 = A[REAL[name]]['games'][:, 1]
            score = np.stack([t['score'][s:s + H] for t, s in zip(tr, s0)])
            row['score_read'] = float((f['score'] == score).mean())
            row['true_state_play'] = bins((np.stack([t['state'][s:s + H] for t, s in zip(tr, s0)]) == 0).astype(float), H)
        out[name] = row
    # paired readings: the decoder (replay vs real, same frames) and the dream against the real future
    if 'replay' in F and 'real_start' in F:
        r, x, lk = F['real_start'], F['replay'], looks['replay']
        tr = [J.truth(D.episode_fields(eps[e])) for e, _ in A['replay']['games']]
        H = r['ready'].shape[1]
        score = np.stack([t['score'][16:16 + H] for t in tr])
        real_in = J.in_window(r['pacman'][..., 0, :2].reshape(-1, 1, 2), lk.reshape(-1, 2)).reshape(lk.shape[:2])
        has = np.isfinite(r['pacman'][..., 0, 0])
        hit = matched(x['pacman'][..., 0, :], r['pacman'][..., 0, :], 8)
        gh = {}
        for g in (*J.GHOSTS, 'scared'):
            rin = J.in_window(r[g][..., 0, :2].reshape(-1, 1, 2), lk.reshape(-1, 2)).reshape(lk.shape[:2])
            gh_has = np.isfinite(r[g][..., 0, 0])
            gm = matched(x[g][..., 0, :], r[g][..., 0, :], 8)
            gh[g] = {'in_window': float(gm[gh_has & rin].mean()), 'outside': float(gm[gh_has & ~rin].mean())}
        rp, xp = np.stack([tracked(p) for p in r['pellets']]), np.stack([tracked(p) for p in x['pellets']])
        out['decoder'] = {
            'pacman_within_8px': {'in_window': float(hit[has & real_in].mean()), 'outside': float(hit[has & ~real_in].mean())},
            'ghosts_within_8px': gh,
            'score_read': float((x['score'] == score).mean()), 'score_read_real': float((r['score'] == score).mean()),
            'lives_equal': float((x['lives'] == r['lives']).mean()), 'ready_equal': float((x['ready'] == r['ready']).mean()),
            'pellets_equal': float((rp == xp).mean()), 'wall_err': [float(r['wall_err'].mean()), float(x['wall_err'].mean())],
            'eaten_jaccard': bins(jaccard(xp, rp), H),
            'dots_disagreeing': bins((xp[..., :240] != rp[..., :240]).sum(-1).astype(float), H)}
    for dream, real in (('open_start', 'real_start'), ('open_mid', 'real_mid')):
        if dream not in F or real not in F:
            continue
        d, r, lk = F[dream], F[real], looks[dream]
        H = d['ready'].shape[1]
        rp, dp = np.stack([tracked(p) for p in r['pellets']]), np.stack([tracked(p) for p in d['pellets']])
        jac = jaccard(dp, rp)
        real_in = J.in_window(r['pacman'][..., 0, :2].reshape(-1, 1, 2), lk.reshape(-1, 2)).reshape(lk.shape[:2])
        has = np.isfinite(r['pacman'][..., 0, 0]) & real_in
        hit = matched(d['pacman'][..., 0, :], r['pacman'][..., 0, :], 12) & has
        out[dream + '_vs_real'] = {
            'eaten_jaccard': bins(jac, H), 'dots_disagreeing': bins((dp[..., :240] != rp[..., :240]).sum(-1).astype(float), H),
            'pacman_on_true_path_in_window': [float(hit[:, a:a + BIN].sum() / max(has[:, a:a + BIN].sum(), 1))
                                              for a in range(0, H, BIN)],
            'ready_agree': bins((d['ready'] == r['ready']).astype(float), H),
            'sampled_reward_per_1000': 1000 * float(A[dream]['reward'].sum() / A[dream]['reward'].size),
            'sampled_done': int(A[dream]['done'].sum()),
            'real_reward_per_1000': 1000 * float(np.mean([D.episode_fields(eps[e])['rewards'].numpy()[s:s + H].sum() / H
                                                           for e, s in A[dream]['games']])),
            'real_game_overs': int(sum(D.episode_fields(eps[e])['terminated'].numpy()[s:s + H].sum() for e, s in A[dream]['games']))}
    (RUN / 'report.json').write_text(json.dumps(out, indent=1) + '\n')
    print(json.dumps(out, indent=1))


def media(streams=(0, 1, 2), times=(0, 104, 160, 256, 512, 1024, 1536, 2047)):
    """Side-by-side video (real | teacher-forced decode | dream; the look's window outlined in the decode and the
    dream) of open_start's first games, and contact sheets at fixed times (rows) for each."""
    import cv2
    A = {k: np.load(RUN / f'{k}.npz') for k in ('replay', 'open_start')}
    eps = D.load_split(cfg())['dev']
    (RUN / 'media').mkdir(exist_ok=True)
    for i in streams:
        e, s = A['open_start']['games'][i]
        H = A['open_start']['key'].shape[1]
        real = D.frames_of(eps[e], s, s + H - 1)
        rep, dr = (np.load(RUN / f'{k}.npy', mmap_mode='r')[i] for k in ('replay', 'open_start'))
        def panel(t):
            out = []
            for name, x in (('real', real), ('replay', rep), ('open_start', dr)):
                f = np.array(x[t])
                if name != 'real':
                    r, c = A[name]['look_r'][i, t], A[name]['look_c'][i, t]
                    cv2.rectangle(f, (int((c - 1) * 32), int((r - 1) * 32)), (int((c + 2) * 32) - 1, int((r + 2) * 32) - 1), (255, 255, 255), 1)
                cv2.putText(f, f'{name} {t}', (2, 284), cv2.FONT_HERSHEY_PLAIN, 0.8, (255, 255, 255), 1)
                out.append(f)
            return np.concatenate(out, 1)
        vid = cv2.VideoWriter(str(RUN / 'media' / f'game_{i}.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), 30, (288 * 3, 288))
        for t in range(H):
            vid.write(cv2.cvtColor(panel(t), cv2.COLOR_RGB2BGR))
        vid.release()
        sheet = np.concatenate([panel(t) for t in times if t < H], 0)
        cv2.imwrite(str(RUN / 'media' / f'sheet_{i}.png'), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
        print('media', i, flush=True)


if __name__ == '__main__':
    {'features': lambda: features(sys.argv[2:]), 'report': report, 'media': media}[sys.argv[1]]()
