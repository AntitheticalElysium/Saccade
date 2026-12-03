"""Across games: does the score line's 3x3 periphery input determine the score? (collisions = one view, two scores)"""
import json, numpy as np, torch, torch.nn.functional as F
from saccade import data as D
eps = json.load(open('artifacts/pacman_v1/episodes.json'))
man = json.load(open('artifacts/pacman_v1/manifest.json'))
# map episode index -> (shard, slot) through the shards' episode order
loc, i = [], 0
for s, sh in enumerate(man['shards']):
    for j in range(sh.get('episodes', 0) if isinstance(sh, dict) else 0):
        loc.append((s, j))
print('shard keys', list(man['shards'][0].keys()) if isinstance(man['shards'][0], dict) else man['shards'][0])
def periph(x):
    c = torch.from_numpy(x).float().reshape(-1, 9, 32, 9, 32, 3).permute(0, 1, 3, 5, 2, 4).reshape(-1, 3, 32, 32)
    return torch.round(F.adaptive_avg_pool2d(c, 3)).reshape(len(x), 81, 27)
views, nf = {}, 0
order = np.argsort([-e['score'] for e in eps])[:6].tolist() + [1, 50, 200]
for k in order:
    s, j = loc[k]
    f = D.episode_fields(D.Episode(s, j, 0, 'x', 'artifacts/pacman_v1'))
    T = len(f['observations'])
    r = np.asarray(f['rewards'], float); score = np.r_[0, np.cumsum(r)][:T].astype(int)
    for a in range(0, T, 2000):
        fr = D.frames_of(D.Episode(s, j, T - 1, 'x', 'artifacts/pacman_v1'), a, min(a + 1999, T - 1))
        P = periph(fr)[:, 0:9].numpy().astype(np.int16)
        for t in range(len(fr)):
            views.setdefault(P[t].tobytes(), set()).add(int(score[a + t]))
        nf += len(fr)
    print('episode', k, 'score', eps[k]['score'], 'frames', T, flush=True)
scores = set().union(*views.values())
amb = [sorted(v) for v in views.values() if len(v) > 1]
print(f'frames {nf}, distinct scores {len(scores)}, views {len(views)}, views with >1 score {len(amb)}', amb[:5])
