"""Does a place look like itself when we come back? What Craftax gives for free and a camera doesn't. Data only, no model.

For each cell of a target frame, its newest earlier sighting (at least 5 steps old, as the reader's): how much of the cell's coarse
patch (3 x 3 pixels) the remembered patch explains when it is COPIED, as a value read by address is; and, in the mazes, when the old
frame is looked up along the new view's rays (WARPED: the viewpoint applied). R2 against the mean patch of each screen cell.
    PYTHONPATH=<the maze arm> python -P appearance.py"""
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
from saccade import data as D, space as SP, train as TR

ROOT = Path(__file__).resolve().parents[3]
FOCAL, C0 = 32 / np.tan(np.radians(40)), 32.


def coarse(f):                                                           # [n, 63, 63, C] -> [n, 81, 9, C]
    n, C = len(f), f.shape[-1]
    x = f.float().reshape(n, 9, 7, 9, 7, C).permute(0, 1, 3, 5, 2, 4).reshape(-1, C, 7, 7)
    return torch.round(F.adaptive_avg_pool2d(x, 3)).flatten(2).transpose(1, 2).reshape(n, 81, 9, C)


def r2(x, y, base):
    """Percent of the targets' own spread around the reference that x explains. (The first version divided by the spread of the
    PREDICTION, so every row had its own scale: Codex, 20261222_camera_transfer.)"""
    return 100 * (1 - float((x - y).square().sum() / (y - base).square().sum()))


def craftax():
    keep = []
    for g in range(89, 95):
        z = np.load(ROOT / f"artifacts/craftax_persistent_v1/labels/batch-{g:06d}.npz")
        eps = torch.load(ROOT / f"artifacts/craftax_persistent_v1/shard-{g:06d}.pt", weights_only=False, mmap=True)["episodes"]
        off = np.r_[0, np.cumsum(z["ep_T"] + 1)]
        for w in np.unique(z["ep_world"])[::3]:
            e = int(np.nonzero(z["ep_world"] == w)[0][0]); s = slice(off[e], off[e + 1]); pos, light = z["s_pos"][s], z["s_light"][s]
            if len(pos) < 200: continue
            f = torch.from_numpy(eps[e]["observations"].numpy()); rng = np.random.default_rng(int(w)); cell = np.stack(np.divmod(np.arange(63), 9), 1) - (3, 4)
            for t in rng.integers(100, len(pos), 10):
                here = pos[t] + cell; age = np.full(63, -1); src = np.zeros(63, int)
                for u in range(t - 5, -1, -1):
                    q = here - pos[u] + (3, 4); ok = (q >= 0).all(1) & (q < (7, 9)).all(1) & (age < 0)
                    age[ok], src[ok] = t - u, (q[:, 0] * 9 + q[:, 1])[ok]
                    if (age >= 0).all(): break
                k = (age >= 0) & (np.arange(63) != 31) & (src != 31); us = np.unique(t - age[k]); C = coarse(f[np.r_[t, us]]); at = {u: i + 1 for i, u in enumerate(us)}
                now = C[0, np.nonzero(k)[0]]; old = torch.stack([C[at[t - a], b] for a, b in zip(age[k], src[k])])
                keep.append((now, old, np.nonzero(k)[0], np.full(k.sum(), min(light[t], light[t - age[k]].min()) > .9), age[k]))
    now, old = (torch.cat([q[i] for q in keep]) for i in (0, 1)); cell, day, age = (np.concatenate([q[i] for q in keep]) for i in (2, 3, 4))
    base = torch.stack([now[cell == c].mean(0) if (cell == c).any() else now.mean(0) for c in range(63)])[cell]
    for name, m in (("both by day", day), ("any light", np.ones_like(day))): print(f"Craftax, {name:12s} copied {r2(old[m], now[m], base[m]):6.1f}%   ({m.sum()} cells)")


def maze():
    dev = D.load_split(TR.load_cfg())["dev"]; rows = []
    ring = np.array([(i // 9 in (0, 8)) or (i % 9 in (0, 8)) for i in range(81)])
    for m, e in enumerate(dev):
        E = D.episode_fields(e); g = torch.as_tensor(E["geometry"].numpy()); f = torch.from_numpy(E["observations"].numpy()); rng = np.random.default_rng(m)
        prompt = f[:, 0, 30, :3].int()                                   # the border's colour
        for t in np.sort(rng.integers(64, len(g), 12)):
            t = int(t); x = SP.point(g[:t - 4]); V = SP.view(g[t]); true = SP.point(g[t])[:, 3]; uv, w = SP.project(V, x[..., :3]); c = uv.floor()
            ok = (w > .05) & ((c >= 0) & (c < 9)).all(-1); cell = (c[..., 1].clamp(0, 8) * 9 + c[..., 0].clamp(0, 8)).long(); ok &= (w / true[cell]).log().abs() < .15; ok &= x[..., 3] < 99
            r, s = ok.nonzero(as_tuple=True); best = torch.full((81,), -1).scatter_reduce(0, cell[r, s], r * 81 + s, "amax"); k = ((best >= 0) & (true < 99)).nonzero()[:, 0]
            if not len(k): continue
            R, S = best[k] // 81, best[k] % 81; frames = f[R]; now = coarse(f[t:t + 1])[0, k]; old = coarse(frames)[torch.arange(len(k)), S]
            # warped: each of the target cell's 49 pixels, by its own depth, looked up in the old frame
            depth = .1 * 1000 ** (f[t, ..., 3].double() / 255); px = torch.arange(63) + .5
            yy, xx = torch.meshgrid(px, px, indexing="ij"); K = torch.linalg.inv(V[:, :3].double()); cam = -K @ V[:, 3].double()
            X = cam + (torch.stack([xx / 7, yy / 7, torch.ones_like(xx)], -1).double() * depth[..., None]) @ K.T
            X = X.reshape(9, 7, 9, 7, 3).permute(0, 2, 1, 3, 4).reshape(81, 49, 3)[k]; u, ww = SP.project(SP.view(g[R]).double()[:, None], X)
            ij = (u * 7).floor().long(); inside = (ww > .05) & ((ij >= 0) & (ij < 63)).all(-1); ij = ij.clamp(0, 62); got = frames[torch.arange(len(k))[:, None], ij[..., 1], ij[..., 0]].float()
            seen = frames[torch.arange(len(k))[:, None], ij[..., 1], ij[..., 0], 3].double(); hit = inside & ((.1 * 1000 ** (seen / 255) / ww).log().abs() < .15)
            got = torch.where(hit[..., None], got, frames[torch.arange(len(k)), (S // 9 * 7 + 3), (S % 9 * 7 + 3)].float()[:, None]); war = torch.round(F.adaptive_avg_pool2d(got.reshape(-1, 7, 7, 4).permute(0, 3, 1, 2), 3)).flatten(2).transpose(1, 2)
            a = (x[R, S, :3].double() - cam); there = -torch.linalg.solve(SP.view(g[R])[:, :, :3].double(), SP.view(g[R])[:, :, 3:].double())[..., 0]; b = x[R, S, :3].double() - there
            ang = torch.rad2deg(torch.arccos((F.normalize(a, dim=-1) * F.normalize(b, dim=-1)).sum(-1).clamp(-1, 1)))
            rows.append((now, old, war, k, (x[R, S, 3] / w[R, S]).log(), ang, t - R, torch.as_tensor(ring)[k], torch.as_tensor(ring)[S], (prompt[R] != prompt[t]).any(-1)))
    now, old, war, cell, scale, ang, age, rn, rs, other = (torch.cat([q[i] for q in rows]) for i in range(10))
    base = torch.stack([now[cell == c].mean(0) if (cell == c).any() else now.mean(0) for c in range(81)])[cell]; clean = ~rn & ~rs; rgb = slice(0, 3)
    show = lambda name, m: print(f"  {name:44s} copied {r2(old[m][..., rgb], now[m][..., rgb], base[m][..., rgb]):6.1f}%   warped {r2(war[m][..., rgb], now[m][..., rgb], base[m][..., rgb]):6.1f}%   ({int(m.sum())} cells, {100 * float(m.float().mean()):.0f}%)")
    print("Mazes, colour, newest sighting of the right surface"); show("neither cell under the coloured border", clean); old_ = age >= 65; show("  last read 65 or more steps ago", clean & old_)
    for a, b in ((-9, -.7), (-.7, -.2), (-.2, .2), (.2, .7), (.7, 9)): show(f"  seen from {np.exp(a):.1f} to {np.exp(b):.1f} times as far as now" if a > -9 and b < 9 else ("  seen from less than half as far" if a == -9 else "  seen from more than twice as far"), clean & (scale >= a) & (scale < b))
    for a, b in ((0, 10), (10, 30), (30, 60), (60, 181)): show(f"  viewing direction {a} to {b} degrees apart", clean & (ang >= a) & (ang < b))
    print("The coloured border (the prompt)"); print(f"  {100 * ring.mean():.0f}% of cells touch it; {100 * float(rs.float().mean()):.0f}% of recalled cells came from one; of those, {100 * float(other[rs].float().mean()):.0f}% carry a colour that is no longer the prompt")
    show("the asking cell touches it, same prompt", rn & ~other); show("the asking cell touches it, another prompt", rn & other); show("inside cell recalling from a border cell", ~rn & rs)
    print(f"Views: median scale change x{float(scale.abs().median().exp()):.2f}, median angle {float(ang.median()):.0f} degrees; more than 30 degrees {100 * float((ang > 30).float().mean()):.0f}%, more than a factor 1.5 {100 * float((scale.abs() > .405).float().mean()):.0f}%")


if __name__ == "__main__":
    torch.set_num_threads(3); craftax(); maze()
