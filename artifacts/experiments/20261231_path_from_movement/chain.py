"""AP1.7's stored answers on 96 held-out mazes, read again: its answers about 4 steps ago, chained by hand, against its direct answers. Numpy only; Codex's folder is only read.

    .venv/bin/python artifacts/experiments/20261231_path_from_movement/chain.py
"""
import sys, os, glob, numpy as np, torch
R = "/home/antithetical/EPITA/PERSO/DynamicHorizons-Mamba-JEPA/"; A = R + "artifacts/experiments/20261230_ap17/"
sys.dont_write_bytecode = True; os.environ["CUDA_VISIBLE_DEVICES"] = ""; os.chdir(R)
import json
man = json.load(open("artifacts/maze_v2/manifest.json")); shards = {}
def fields(s, j):
    if s not in shards: shards.clear(); shards[s] = torch.load("artifacts/maze_v2/" + man["shards"][s]["file"], weights_only=False, mmap=True)["episodes"]
    return shards[s][j]
def path(d):
    a = np.cumsum(d[:, 2].astype(float)); c, s = np.cos(a - d[:, 2]), np.sin(a - d[:, 2]); return np.stack([np.cumsum(c * d[:, 0] - s * d[:, 1]), np.cumsum(s * d[:, 0] + c * d[:, 1]), a], -1)
def rel(old, new):
    d, a = new[..., :2] - old[..., :2], old[..., 2]; return np.stack([np.cos(a) * d[..., 0] + np.sin(a) * d[..., 1], -np.sin(a) * d[..., 0] + np.cos(a) * d[..., 1], new[..., 2] - a], -1)
def corrupt(d, seed, s=.05, n=.05, h=5.):                                      # senses.corrupt, "poor"
    rng = np.random.default_rng(seed); a, b, c = rng.standard_normal(1001), rng.standard_normal((1000, 2)), rng.standard_normal((1000, 1))
    step = d[1:].astype(np.float64); r = np.linalg.norm(step[:, :2], axis=-1, keepdims=True); seg = (np.cumsum(r) // 20).astype(int); out = step.copy()
    out[:, :2] = step[:, :2] * (1 + s * a[seg, None]) + n * r * b[:len(r)]; out[:, 2:] += np.radians(h) * np.sqrt(r / 100) * c[:len(r)]; return np.concatenate([np.zeros((1, 3)), out])
def compose(rs):                                                               # a chain of relations (new camera in the old one's axes) -> path
    p = np.zeros((len(rs) + 1, 3))
    for i, (x, y, t) in enumerate(rs): c, s = np.cos(p[i, 2]), np.sin(p[i, 2]); p[i + 1] = p[i] + [c * x - s * y, s * x + c * y, t]
    return p
LAGS = [")]
exec(head)
LAGS = [1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 128, 256, 512]; wrap = lambda x: (x + np.pi) % (2 * np.pi) - np.pi; nm = lambda x: np.linalg.norm(x, axis=-1)
def load(u, case="poor"):
    out = []
    for f in sorted(glob.glob(A + f"run/replay/{u}/{case}/*.npz"), key=lambda p: tuple(map(int, os.path.basename(p)[:-4].split("-")))):
        z = np.load(f); s, j = map(int, z["group"]); d = fields(s, j)["geometry"].numpy()[:, -3:]; x = z["extra"].astype(float)
        out.append((path(d), path(corrupt(d, [28439, s, j])), z["stamp"], np.stack([x[..., 0], x[..., 1], np.arctan2(x[..., 3], x[..., 2])], -1)))
    return out
for u in (2500, 1875, 1250):
    G = load(u); i4 = LAGS.index(4)
    E = [np.c_[e[1:, i4, :2] - rel(T[t[1:] - 4], T[t[1:]])[:, :2], wrap(e[1:, i4, 2] - rel(T[t[1:] - 4], T[t[1:]])[:, 2])] for T, N, t, e in G]
    b = np.stack([e.mean(0) for e in E]); al = np.concatenate(E); print(f"\nupdate {u}. Error of its 4-step answers: heading mean {np.degrees(al[:, 2].mean()):+.2f} deg, spread {np.degrees(al[:, 2].std()):.2f}; the mean of each maze lies between {np.degrees(b[:, 2].min()):+.2f} and {np.degrees(b[:, 2].max()):+.2f}; forward {al[:, 0].mean():+.3f} m (spread {al[:, 0].std():.3f}), left {al[:, 1].mean():+.3f} ({al[:, 1].std():.3f})")
    for name, sub in (("chained as they are", lambda k: np.zeros(3)), ("one heading bias removed", lambda k: np.r_[0, 0, np.concatenate([E[m][:, 2] for m in range(len(E)) if m % 2 != k % 2]).mean()]), ("three biases removed", lambda k: np.concatenate([E[m] for m in range(len(E)) if m % 2 != k % 2]).mean(0))):
        res = {l: [] for l in (16, 64, 128, 256, 512)}
        for k, (T, N, t, e) in enumerate(G):
            c = compose(e[1:, i4] - sub(k))                                     # (the bias is measured on the other half of the mazes)
            for l in res: q = l // 4; r, y = rel(c[:-q], c[q:]), rel(T[t[:-q]], T[t[q:]]); res[l].append((nm(r[:, :2] - y[:, :2]).mean(), np.degrees(np.abs(wrap(r[:, 2] - y[:, 2]))).mean()))
        print(f"   {name:26s}" + "  ".join(f"{l}: {np.mean([v[0] for v in r]):5.2f} m {np.mean([v[1] for v in r]):5.1f} deg" for l, r in res.items()))
    print("   asked directly            " + "  ".join(f"{l}: {np.mean([nm(e[t >= l, LAGS.index(l), :2] - rel(T[t[t >= l] - l], T[t[t >= l]])[:, :2]).mean() for T, N, t, e in G]):5.2f} m" for l in (16, 64, 128, 256, 512)))
