"""The other things Craftax gives for free, each measured in both worlds where it can be. Data only, no model.
    PYTHONPATH=<the maze arm>:. python -P assumptions.py"""
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
from saccade import data as D, space as SP, train as TR
from appearance import coarse
torch.set_num_threads(3)
ROOT = Path(__file__).resolve().parents[3]
dev = D.load_split(TR.load_cfg())["dev"]; F0 = 32 / np.tan(np.radians(40))
pct = lambda v: f"{100 * float(v):.0f}%"
old = torch.load(ROOT / "artifacts/craftax_support_v2/shard-000400.pt", weights_only=False, mmap=True)["episodes"] + torch.load(ROOT / "artifacts/craftax_support_v2/shard-000410.pt", weights_only=False, mmap=True)["episodes"]
old = [e for e in old if len(e["actions_taken"]) > 80]
L = np.load(ROOT / "artifacts/eda/s0/s0_train_labels.npz"); rng = np.random.default_rng(0)

print("1. MOTION: how far the picture moves in one step, and what is new")
shift, new, inner, last4, only_old = [], [], [], [], []
ring = torch.tensor([(i // 9 in (0, 8)) or (i % 9 in (0, 8)) for i in range(81)])
for m, e in enumerate(dev):
    g = torch.as_tensor(D.episode_fields(e)["geometry"].numpy())
    for t in rng.integers(64, len(g), 8):
        t = int(t); P = SP.point(g[t - 1]); uv, w = SP.project(SP.view(g[t]), P[:, :3]); k = (P[:, 3] < 99) & (w > .05); at = torch.stack([torch.arange(81) % 9, torch.arange(81) // 9], -1) + .5
        shift.append((uv - at)[k].norm(dim=-1).median())
        x = SP.point(g[:t]); u, ww = SP.project(SP.view(g[t]), x[..., :3]); c = u.floor(); true = SP.point(g[t])[:, 3]; cell = (c[..., 1].clamp(0, 8) * 9 + c[..., 0].clamp(0, 8)).long()
        ok = (ww > .05) & ((c >= 0) & (c < 9)).all(-1) & ((ww / true[cell]).log().abs() < .15); r, s = ok.nonzero(as_tuple=True); last = torch.full((81,), -1).scatter_reduce(0, cell[r, s], r, "amax"); solid = true < 99
        fresh = solid & (last < 0); new.append(fresh.float().sum() / solid.sum()); inner.append((int((fresh & ~ring).sum()), int(fresh.sum()))); last4.append(((last >= t - 4) & solid).sum() / solid.sum()); only_old.append(((last >= 0) & (last < t - 4) & solid).sum() / solid.sum())
shift = torch.stack(shift); inner = np.array(inner)
print(f"   mazes: the picture moves {float(shift.median()):.2f} cells per step (90th percentile {float(shift.quantile(.9)):.1f}); Craftax: exactly 0 or 1")
print(f"   mazes: {pct(torch.stack(last4).mean())} of surface cells show something the last 4 frames showed, {pct(torch.stack(only_old).mean())} only something older, {pct(torch.stack(new).mean())} something new; {pct(inner[:, 0].sum() / inner[:, 1].sum())} of the new cells are inside the frame, not at its edge (Craftax: 0%)")

print("2. MOVEMENT: can the command alone foretell the step?")
act, mo = [], []
for e in dev: E = D.episode_fields(e); act.append(E["actions_taken"].numpy()); mo.append(E["geometry"].numpy()[:, -3:])
A = np.concatenate([a[1:] for a in act]); Y = np.concatenate([q[2:] for q in mo]); X = np.concatenate([q[1:-1] for q in mo]); half = np.arange(len(A)) % 2 == 0
def explained(features):
    B = np.concatenate([(A == a)[:, None] * np.c_[np.ones(len(A)), features] for a in range(6)], 1) if features is not None else (A[:, None] == np.arange(6)).astype(float)
    W, *_ = np.linalg.lstsq(B[half], Y[half], rcond=None); R = Y[~half] - B[~half] @ W; return 1 - R.var(0) / Y[~half].var(0)
a, b = explained(None), explained(X)
print("   share of the motion explained (forward, sideways, turn): by the command " + ", ".join(pct(v) for v in a) + "; with the previous step's sensed motion " + ", ".join(pct(v) for v in b))
f = np.isin(A, (1, 4, 5)); print(f"   {pct((Y[f, 0] < .1).mean())} of forward commands are blocked or nearly (< 10 cm)")

print("3. A CELL HOLDS ONE THING")
split, seen = [], []
for m, e in enumerate(dev[::2]):
    f = D.episode_fields(e)["observations"].numpy()[rng.integers(0, 1001, 12)]; d = f[:, :, :, 3].astype(float).reshape(-1, 9, 7, 9, 7).transpose(0, 1, 3, 2, 4).reshape(-1, 49); near = d.min(1) < 254
    split.append(((d.max(1) - d.min(1)) * np.log(1000) / 255 > np.log(1.3))[near])
print(f"   mazes: {pct(np.concatenate(split).mean())} of surface cells span two distances (30% apart or more), stored as one point; Craftax: none")

print("4. THE COARSE TOKEN: 16 numbers per cell, from 3 x 3 pixels")
def rank(p): p = p.reshape(-1, p.shape[-2] * p.shape[-1]).double(); p = p - p.mean(0); ev = torch.linalg.eigvalsh(p.T @ p).flip(0); return float(ev[:16].sum() / ev.sum()), float(ev.sum() ** 2 / ev.square().sum())
mz = torch.cat([coarse(torch.from_numpy(D.episode_fields(e)["observations"].numpy()[np.sort(rng.integers(0, 1001, 10))])) for e in dev]); cr = torch.cat([coarse(torch.from_numpy(e["observations"].numpy()[np.sort(rng.integers(0, len(e["observations"]), 20))])) for e in old])[:, :63]
for n, p in (("mazes", mz), ("Craftax", cr)): v, r = rank(p); print(f"   {n}: the best 16 directions hold {100 * v:.1f}% of the patches' variance (effective rank {r:.1f} of {p.shape[-1] * 9})")

print("5. LIGHT: the frame's six colour statistics, which scale every cell's features")
st = lambda f: torch.cat([(f[..., :3].float() / 255).mean((1, 2)), (f[..., :3].float() / 255).std((1, 2))], -1)
ms = [st(torch.from_numpy(D.episode_fields(e)["observations"].numpy()[::10])) for e in dev]; within = torch.stack([q.std(0) for q in ms]).mean(0); print(f"   mazes: the light never changes, yet the frame's brightness varies by {100 * float(within[:3].mean() / torch.cat(ms)[:, :3].mean()):.0f}% within one maze, from what is in view alone")
day = L["s_light"]; off = np.r_[0, np.cumsum(L["ep_T"] + 1)]; ids = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(L["ep_shard"], L["ep_slot"]))}; D_, N_ = [], []
for sh in (400, 410):
    for sl, e in enumerate(torch.load(ROOT / f"artifacts/craftax_support_v2/shard-{sh:06d}.pt", weights_only=False, mmap=True)["episodes"]):
        if (sh, sl) in ids: i = ids[sh, sl]; l = day[off[i]:off[i + 1]]; s = st(e["observations"]); (D_.append(s[l > .95].std(0)) if (l > .95).sum() > 20 else None); N_.append(s.mean(0))
print(f"   Craftax by day: {100 * float(torch.stack(D_)[:, :3].mean() / torch.stack(N_)[:, :3].mean()):.0f}%")

print("6. TIME: how much one step changes the coarse picture, and how long things last")
def change(fr, k, rows): c = coarse(fr)[:, :rows].float(); return float((c[k:, ..., :3] - c[:-k, ..., :3]).abs().mean() / c[..., :3].std())
for k in (1, 4, 8): print(f"   after {k} steps: mazes {np.mean([change(torch.from_numpy(D.episode_fields(e)['observations'].numpy()[:300]), k, 81) for e in dev[::8]]):.2f}, Craftax {np.mean([change(e['observations'][:300], k, 63) for e in old[::4]]):.2f} (of the picture's own spread)")
gap = np.concatenate([np.diff(np.nonzero(D.episode_fields(e)["rewards"].numpy())[0]) for e in dev]); print(f"   mazes: {np.median(gap):.0f} steps between rewards (median); forecasts reach 8 steps = 2 s, imitation 8, dreams 15 = under 4 s")

print("7. THE OBJECTS, and what is out of view")
size, seenpx, vis, known, dist = [], [], [], [], []
for e in dev:
    E = D.episode_fields(e); g = torch.as_tensor(E["geometry"].numpy()); f = E["observations"].numpy(); tg = E["targets"].numpy(); n = int(E["size"]); xy = (tg - n / 2) * 2.; X = torch.as_tensor(np.c_[xy, np.full(len(xy), .3)], dtype=torch.float32)
    uv, w = SP.project(SP.view(g)[:, None], X[None]); px = (uv * 7); i = px.floor().long(); inside = (w > .3) & ((i >= 0) & (i < 63)).all(-1); d = .1 * 1000 ** (torch.as_tensor(f[..., 3]).double() / 255)
    at = d[torch.arange(len(g))[:, None], i[..., 1].clamp(0, 62), i[..., 0].clamp(0, 62)]; v = inside & ((at - w).abs() < .9)
    colours = np.array([[170, 38, 30], [99, 170, 88], [39, 140, 217], [93, 105, 199], [220, 193, 59], [220, 128, 107]]) / 220 * 255 * .7
    cur = np.abs(f[:, 0, 30, :3][:, None].astype(float) - colours[None, :len(xy)]).sum(-1).argmin(1); vc = v[torch.arange(len(g)), cur]
    kn = torch.zeros(len(g), dtype=torch.bool); ever = v.int().cummax(0).values.bool(); kn = ever[torch.arange(len(g)), cur]
    vis.append(vc.float().mean()); known.append((kn & ~vc).float().mean()); r = .6 * F0 / w[v]; size.append(r * 2); dist.append(w[v])
size = torch.cat(size); print(f"   an object in view is {float(size.median()):.0f} pixels wide (median); {pct((size < 7).float().mean())} are under one 7-pixel cell, {pct((size < 2.33).float().mean())} under one coarse pixel")
print(f"   the requested object is in view {pct(torch.stack(vis).mean())} of the time; seen earlier but out of view now {pct(torch.stack(known).mean())}")

print("8. THE SCREEN CELL'S OWN HISTORY (what the record keeps)")
def corr(c, k): a, b = c[k:].reshape(-1), c[:-k].reshape(-1); return float(torch.corrcoef(torch.stack([a, b]))[0, 1])
for k in (1, 4, 16):
    z = [coarse(torch.from_numpy(D.episode_fields(e)["observations"].numpy()[:400]))[..., :3] for e in dev[::8]]; q = [coarse(e["observations"][:400])[:, :63, :, :3] for e in old[::4] if len(e["observations"]) > 60]
    h = [coarse(e["observations"][:400])[:, 63:, :, :3] for e in old[::4] if len(e["observations"]) > 60]
    print(f"   same screen cell {k} steps apart: correlation {np.mean([corr(x.float(), k) for x in z]):.2f} in mazes, {np.mean([corr(x.float(), k) for x in q]):.2f} on Craftax's map, {np.mean([corr(x.float(), k) for x in h]):.2f} on its status rows")
