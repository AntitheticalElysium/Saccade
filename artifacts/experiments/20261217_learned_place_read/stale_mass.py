"""Where does the learned place read's residual error on witnessed changes come from? Data bookkeeping only:
for each S1 `archive_after_seen_change` cell, the learned blend's weight (age^-1.676; the match term is ~constant
among candidates) on (a) poses that saw only the pre-change terrain (address staleness) and (b) pre-change frames
averaged into poses also written after the change (content staleness: RLS keyed by pose, no forgetting)."""
import sys, json, numpy as np, torch
sys.path.insert(0, '/home/antithetical/EPITA/PERSO/DynamicHorizons-Mamba-JEPA')
from saccade.eval import ap1_metrics as AM, gates as G
from saccade.eval import s1 as S1
R = '/home/antithetical/EPITA/PERSO/DynamicHorizons-Mamba-JEPA/'
L = dict(np.load(R + 'artifacts/eda/s0/s0_dev_labels.npz'))
runs = {'world1': R + 'artifacts/saccade_ap1/p1_world1/s1/', 'learned': R + 'artifacts/experiments/20261217_learned_place_read/run/s1/'}
Z = {k: np.load(v + 'results.samples.npz') for k, v in runs.items()}
n = len(Z['world1']['prior_p'])
ep, ts = Z['world1']['episode'][:n], Z['world1']['time'][:n]
assert (Z['learned']['episode'][:n] == ep).all() and (Z['learned']['time'][:n] == ts).all()
target, masks = AM.panels(L, ep, ts)
M = masks['archive_after_seen_change']
dev = 'cuda'
ck = R + 'artifacts/saccade_ap1/p1_world1/ckpt_10.pt'
ok = {}
for k in runs:
    reader = S1.load_reader(runs[k] + 'results.reader.pt', ck, dev)
    gp = torch.from_numpy(Z[k]['generated_p'][:n]); gv = torch.from_numpy(Z[k]['generated_v'][:n])
    with torch.no_grad():
        ok[k] = AM.terrain(reader, gp, gv, dev) == target
print('n cells', M.sum(), {k: ok[k][M].mean() for k in ok})
grids = G.episode_grids(L)
OFF = AM.OFF
B = -1.676
rows = []
for i, c in zip(*np.nonzero(M)):
    g = grids[ep[i]]; t = int(ts[i]); pos = g['pos']; view = g['view'].reshape(len(pos), 63)
    X = pos[t] + OFF[c]
    rel = X[None] - pos[:t + 1]                                   # X relative to each earlier pose
    inv = (np.abs(rel[:, 0]) <= 3) & (np.abs(rel[:, 1]) <= 4)
    tau = np.flatnonzero(inv)
    vals = view[tau, (rel[tau, 0] + 3) * 9 + rel[tau, 1] + 4]
    cur = view[t, c]
    assert vals[-1] == cur
    diff = np.flatnonzero(vals[1:] != vals[:-1])
    if not len(diff):
        rows.append(None); continue
    t_change = tau[diff[-1] + 1]                                  # first in-view frame with the current terrain
    old_val = vals[diff[-1]]
    stored = np.arange(0, t - 4)                                  # frames written by the return (lag 5)
    sp = pos[stored]
    poses, inv_p = np.unique(sp, axis=0, return_inverse=True)
    relp = X[None] - poses
    sees = (np.abs(relp[:, 0]) <= 3) & (np.abs(relp[:, 1]) <= 4) & ~((relp == 0).all(1))
    W, A, C, npre_only, nmixed, npost = [], 0.0, 0.0, 0, 0, 0
    info = []
    for u in np.flatnonzero(sees):
        fr = stored[inv_p == u]
        pre, post = (fr < t_change).sum(), (fr >= t_change).sum()
        age = t - fr.max()
        info.append((age ** B, pre, post))
    w = np.array([a for a, _, _ in info]); w = w / w.sum()
    for wu, (_, pre, post) in zip(w, info):
        if post == 0: A += wu; npre_only += 1
        elif pre > 0: C += wu * pre / (pre + post); nmixed += 1
        else: npost += 1
    # mass on the single newest pose and its stale share
    newest = int(np.argmax(w)); _, pre_n, post_n = info[newest]
    rows.append(dict(i=int(i), c=int(c), ep=int(ep[i]), t=t, since_change=t - int(t_change), A=A, C=C,
                     n_pre_only=npre_only, n_mixed=nmixed, n_post_only=npost, newest_w=float(w[newest]),
                     newest_stale=pre_n / (pre_n + post_n), ok_learned=bool(ok['learned'][i, c]), ok_world1=bool(ok['world1'][i, c])))
rows = [r for r in rows if r is not None]
import collections
def summ(sel, name):
    s = [r for r in rows if sel(r)]
    if not s: return
    f = lambda k: np.mean([r[k] for r in s])
    print(f"{name:28s} n={len(s):4d} addr_stale={f('A'):.3f} content_stale={f('C'):.3f} newest_w={f('newest_w'):.2f} newest_stale_share={f('newest_stale'):.3f} "
          f"pre_only={f('n_pre_only'):.1f} mixed={f('n_mixed'):.1f} post_only={f('n_post_only'):.1f} since_change={np.median([r['since_change'] for r in s]):.0f}")
print('cells analysed', len(rows))
summ(lambda r: True, 'all')
summ(lambda r: r['ok_learned'], 'learned correct')
summ(lambda r: not r['ok_learned'], 'learned wrong')
summ(lambda r: r['ok_world1'], 'world1 correct')
summ(lambda r: not r['ok_world1'], 'world1 wrong')
summ(lambda r: (not r['ok_world1']) and r['ok_learned'], 'fixed by learned')
summ(lambda r: r['ok_world1'] and not r['ok_learned'], 'broken by learned')
# failure rate by dominant stale source
for name, sel in [('A+C<0.2', lambda r: r['A'] + r['C'] < 0.2), ('A+C 0.2-0.5', lambda r: 0.2 <= r['A'] + r['C'] < 0.5),
                  ('A+C>=0.5', lambda r: r['A'] + r['C'] >= 0.5), ('C>A', lambda r: r['C'] > r['A']), ('A>=C', lambda r: r['A'] >= r['C'])]:
    s = [r for r in rows if sel(r)]
    print(f"{name:12s} n={len(s):4d} learned wrong {np.mean([not r['ok_learned'] for r in s]):.3f}  world1 wrong {np.mean([not r['ok_world1'] for r in s]):.3f}")
json.dump(rows, open('/tmp/claude-1000/s/311812486044/scratchpad/stale_mass.json', 'w'))
