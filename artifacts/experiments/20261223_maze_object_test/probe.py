"""The object test's questions, its reader and its controls (PLAN.md).

    python probe.py SOURCE [SEED]        # -> OUT/SOURCE-SEED.npz and a printed line
SOURCE: raw | wide | blind, or what a checkpoint stored (codes.py): NAME/percept | NAME/key | NAME/value0 .. 3 | NAME/value (all four)
Every source is read at the same stored frames, one in three.
"""
import sys, time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "20261223_maze_memory_facts"))
from extract import POOL, RAW, RAY

OUT = Path.home() / ".cache/saccade_runs/20261223_maze_object_test"
FIT, TEST, MOMENTS, EVERY, GAP, RADIUS = range(10, 20), range(20, 30), 24, 3, 65, 0.6
PASSES, WIDTH = 6, 64


def maze(raw, g, j, source):
    """One maze: every stored patch's code [T / EVERY, 81, C], which object its point lies on [T / EVERY, 81] (0: none), and the objects' pixels in each frame."""
    q = lambda k: raw[f"{j}_{k}"]
    T = len(q("goal"))
    if "/" in source:
        name, field = source.split("/")
        z = np.load(OUT / f"codes-{name}/{g}-{j}.npz")
        code = z[field] if field in z else z["value"][:, :, int(field[5:])]
        code = code.reshape(len(code), 81, -1)
    else:
        code = np.einsum("trhcwk,ih,jw->trcijk", q("image")[::EVERY, ..., :3].reshape(-1, 9, 7, 9, 7, 3).astype(np.float32), POOL, POOL, optimize=True).reshape(-1, 9, 9, 27) / 127.5 - 1
        if source == "wide":                                             # beside its own nine colours, the mean colours of the 3 x 3 cells around it
            pad = np.pad(code, ((0, 0), (1, 1), (1, 1), (0, 0)), mode="edge")
            code = np.concatenate([code, sum(pad[:, a:a + 9, b:b + 9] for a in range(3) for b in range(3)) / 9], -1)
        code = code.reshape(len(code), 81, -1)
    depth = q("depth").reshape(T, 81).astype(float)
    x = q("cam")[:, None] + np.einsum("tij,cj,tc->tci", q("rot").reshape(-1, 3, 3), RAY[4::9], depth)
    away = np.linalg.norm(x[:, :, None] - q("objects")[None, None], axis=-1)
    on = np.where((away < RADIUS + 0.03 + 0.01 * depth[..., None]).any(-1) & (x[..., 2] > 0.03) & (depth < 99), away.argmin(-1) + 1, 0)
    return dict(code=torch.from_numpy(code.astype(np.float16)), on=torch.from_numpy(on[::EVERY]), pixels=q("shown_pixels").astype(int), colours=torch.from_numpy(q("colours")), goal=q("goal"))


def questions(z, rng):
    """(moment, objects that can be asked about, whether each was seen before): out of view for GAP steps, seen with 6 pixels or never at all."""
    p, out = z["pixels"], []
    for t in np.sort(rng.choice(np.arange(GAP + 15, len(p)), MOMENTS, replace=False)):
        hidden = p[t - GAP + 1:t + 1].max(0) == 0
        seen, never = p[:t - 4].max(0) >= 6, p[:t + 1].max(0) == 0
        o = np.flatnonzero(hidden & (seen | never))
        if len(o):
            out.append((int(t), o, seen[o]))
    return out


class Reader(nn.Module):
    def __init__(self, C, mean, std):
        super().__init__()
        self.mean, self.std = mean, std.clamp(min=1e-4)                  # every source on one scale
        self.key = nn.Sequential(nn.Linear(C, WIDTH), nn.SiLU(), nn.Linear(WIDTH, WIDTH))
        self.query = nn.Sequential(nn.Linear(3, WIDTH), nn.SiLU(), nn.Linear(WIDTH, WIDTH + 1))    # its last number: the empty answer's score

    def forward(self, code, colour):
        q = self.query(colour)
        return torch.cat([q[:, -1:], q[:, :-1] @ self.key((code - self.mean) / self.std).T / WIDTH ** 0.5], 1)               # [questions, 1 + patches]


def load(groups, source):
    out = []
    for g in groups:
        raw = np.load(RAW / f"raw-{g:05d}.npz")
        out += [(g, j, maze(raw, g, j, source)) for j in range(24)]
    return out


def store(z, t):
    n = len(range(0, t - 4, EVERY))                                      # one stored frame in EVERY, up to the denoiser's window
    return z["code"][:n].flatten(0, 1).float(), z["on"][:n].flatten()


def main():
    source, seed = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 0
    torch.set_num_threads(3), torch.manual_seed(seed)
    tic, rng = time.time(), np.random.default_rng(seed)
    fit = load(FIT, source)
    ask = [(i, *q) for i, (g, j, z) in enumerate(fit) for q in questions(z, np.random.default_rng([g, j, 9]))]
    some = torch.cat([z["code"][::40].flatten(0, 1).float() for _, _, z in fit])
    net = Reader(some.shape[-1], some.mean(0), some.std(0))
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-2)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=PASSES * len(ask))
    hue = lambda z, o: z["colours"][o] * 0 if source == "blind" else z["colours"][o]
    for _ in range(PASSES):
        for k in rng.permutation(len(ask)):
            i, t, o, seen = ask[k]
            z = fit[i][2]
            code, on = store(z, t)
            logp = net(code, hue(z, o)).log_softmax(1)
            right = torch.cat([torch.from_numpy(~seen)[:, None], on[None] == torch.from_numpy(o)[:, None] + 1], 1)
            ok = right.any(1)                                            # an object seen only beside every patch's centre has no answer here
            if ok.any():
                loss = -logp[ok].masked_fill(~right[ok], -torch.inf).logsumexp(1).mean()
                opt.zero_grad(), loss.backward(), opt.step()
            plan.step()

    @torch.no_grad()
    def answers(mazes, swap=0):
        rows = []
        for g, j, z in mazes:
            for t, o, seen in questions(z, np.random.default_rng([g, j, 9])):
                code, on = store(z, t)
                n_obj = len(z["colours"])
                s = net(code, hue(z, (o + swap) % n_obj))
                top = s[:, 1:].argmax(1)
                hit = on[top].numpy()
                full = np.array([(z["pixels"][:t - 4, k] >= 25).any() for k in o])
                for k, v in enumerate(o):
                    rows.append((g * 100 + j, n_obj, t, v, seen[k], hit[k] == v + 1, hit[k] == (v + swap) % n_obj + 1,
                                 float(s[k, 1:].max() - s[k, 0]), (z["goal"][:t - 4] == v).any(), bool((on == v + 1).any()), full[k]))
        return np.array(rows, float)
    test = load(TEST, source)
    a, b = answers(fit), answers(test)
    seen, never = a[:, 4] == 1, a[:, 4] == 0
    grid = np.quantile(a[:, 7], np.linspace(0, 1, 201))                  # the threshold: set on the fitting mazes, equal weight to finding and declining
    best = grid[np.argmax([(a[seen, 5] * (a[seen, 7] > c)).mean() + (a[never, 7] <= c).mean() for c in grid])]
    OUT.mkdir(parents=True, exist_ok=True)
    keep = dict(rows=b, threshold=best)
    if source != "blind":
        keep |= dict(swapped=answers(test, swap=1))
    np.savez_compressed(OUT / f"{source.replace('/', '-')}-{seed}.npz", **keep)
    seen, never = b[:, 4] == 1, b[:, 4] == 0
    print(f"{source} seed {seed}: {seen.sum()} questions about objects seen before, {never.sum()} about objects never seen. Found {100 * b[seen, 5].mean():.1f}%; "
          f"with the threshold, found {100 * (b[seen, 5] * (b[seen, 7] > best)).mean():.1f}%, declined rightly {100 * (b[never, 7] <= best).mean():.1f}%  ({time.time() - tic:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
