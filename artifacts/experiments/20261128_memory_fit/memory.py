"""Will a place-keyed associative memory fit AP1? Part 2, the memory itself on real episodes (GPU, no model).

Vector-HaSH as its code and Methods give it (FieteLab/multiregion-brain-model, src/VectorHaSH; Nature 2025 Methods):
- grid: one-hot phases per module, (row mod lambda, col mod lambda) as in gen_gbook_2d, periods {3, 4, 5, 7}
  (Methods, spatial memory: Ng = 99), a random grid offset per episode (a new room);
- hippocampus: h = ReLU(Whg g - theta), Whg Gaussian N(0, 1) keeping a gamma fraction (gamma 0.1, theta 2.5);
- content: Wsh learned by the iterative pseudoinverse rule (pseudotrain_3d_iterative_step: theta0 = I / eps^2,
  eps 0.01), here written for the frame's visible cells at once (the same least-squares solution). The Methods use
  the exact pseudoinverse; the RL repo's extra W-norm clip at 100 is not applied (it fired on 978 of 2,912
  lane-steps in a smoke and corrupts recall; the largest norm reached is recorded instead);
- two documented settings: "spatial" (Fig. 4: gamma 0.1, theta 2.5) and "item" (Figs. 2-3: gamma 0.6, theta 0.5);
- recall for a place: s_hat = Wsh h(g).
The content is the cell's true block (one-hot, 16 types). Every visible in-bounds cell is written every frame, as
Vector-HaSH writes every observation. Read before the write, at archived revisits (gap > W). Nothing is trained.
Modes:
  recall NH [fp64]   recall of true blocks at archived revisits, 256 DEV episodes, 32 lanes (16 at NH 4096)
  cost               ms per lane-frame for write + read at AP1's 32 lanes and the content width 98; and the
                     forward + backward of a learned per-write weight (World-T3's w) over a chunk
"""
import importlib, json, sys, time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

P1 = importlib.import_module("artifacts.experiments.20261128_memory_fit.places")
HERE = Path(__file__).resolve().parent
DEV = torch.device("cuda")
LAMBDAS, EPS = (3, 4, 5, 7), 0.01
SETTINGS = {"spatial": (0.1, 2.5), "item": (0.6, 0.5)}
NG = sum(l * l for l in LAMBDAS)
NS, WINDOWS, EPISODES = 16, (2, 8), 256
KR, KC = torch.as_tensor(P1.KR, device=DEV), torch.as_tensor(P1.KC, device=DEV)


def grid(rows, cols, off):
    """[L, n] world cells, [L, 2] room offsets -> [L, n, Ng] one-hot module phases."""
    out = []
    for lam in LAMBDAS:
        a, b = (rows + off[:, :1]) % lam, (cols + off[:, 1:]) % lam
        out.append(F.one_hot(a * lam + b, lam * lam))
    return torch.cat(out, -1)


class Memory:
    def __init__(self, lanes, nh, ns, dtype, setting="item", seed=0, symmetric=False):
        gen = torch.Generator().manual_seed(seed)
        gamma, self.theta = SETTINGS[setting]
        w = torch.randn(nh, NG, generator=gen) * (torch.rand(nh, NG, generator=gen) < gamma)
        self.whg = w.to(DEV, dtype)
        self.lanes, self.nh, self.ns, self.dtype, self.symmetric = lanes, nh, ns, dtype, symmetric
        self.P = torch.eye(nh, device=DEV, dtype=dtype).repeat(lanes, 1, 1) / EPS ** 2
        self.W = torch.zeros(lanes, ns, nh, device=DEV, dtype=dtype)
        self.max_norm = 0.0

    def hippo(self, g):
        return torch.relu(g.to(self.dtype) @ self.whg.T - self.theta)

    def reset(self, lanes):
        self.P[lanes] = torch.eye(self.nh, device=DEV, dtype=self.dtype) / EPS ** 2
        self.W[lanes] = 0

    def write(self, H, Y, w=None):
        """H [L, r, nh], Y [L, r, ns] (rows of zeros are no-ops); w [L, r] per-write weight (None = 1)."""
        PH = self.P @ H.transpose(1, 2)                                    # [L, nh, r]
        S = H @ PH
        S = S + torch.diag_embed(torch.ones_like(S[..., 0]) if w is None else 1 / w)
        K = torch.linalg.solve(S, PH.transpose(1, 2)).transpose(1, 2)    # P H (w^-1 + H^T P H)^-1, S symmetric
        R = Y - H @ self.W.transpose(1, 2)
        self.W = self.W + R.transpose(1, 2) @ K.transpose(1, 2)
        self.P = self.P - K @ PH.transpose(1, 2)
        if self.symmetric:
            self.P = 0.5 * (self.P + self.P.transpose(1, 2))
        self.max_norm = max(self.max_norm, float(self.W.flatten(1).norm(dim=1).max()))

    def read(self, H):
        return H @ self.W.transpose(1, 2)


def episodes(n=EPISODES, seed=20261128):
    L = dict(np.load(P1.PR.S.LABELS / "s0_dev_labels.npz"))
    so = np.r_[0, np.cumsum(L["ep_T"] + 1)]
    pick = np.random.default_rng(seed).choice(len(L["ep_T"]), n, replace=False)
    pick = pick[np.argsort(L["ep_T"][pick])]
    return [(L["s_pos"][so[e]:so[e] + L["ep_T"][e] + 1].astype(np.int64), L["s_view"][so[e]:so[e] + L["ep_T"][e] + 1]) for e in pick]


def recall(nh, setting, dtype=torch.float32, symmetric=False):
    lanes = 16 if nh >= 4096 else 32
    eps = episodes()
    stats = {w: dict(n=0, last=0, current=0, changed=0, changed_current=0, unchanged=0, unchanged_last=0,
                     written_change=0, written_change_last=0) for w in WINDOWS}
    write_s = read_s = 0.0
    steps = 0
    max_norm, active, positions = 0.0, 0.0, 0
    gen = np.random.default_rng(1)
    for b0 in range(0, len(eps), lanes):
        batch = eps[b0:b0 + lanes]
        nl, T = len(batch), max(len(p) for p, _ in batch)
        pos = torch.full((nl, T, 2), -1000, dtype=torch.long)
        view = torch.zeros((nl, T, 63), dtype=torch.long)
        for i, (p, v) in enumerate(batch):
            pos[i, :len(p)] = torch.as_tensor(p); view[i, :len(p)] = torch.as_tensor(v.reshape(len(v), -1).astype(np.int64))
        pos, view = pos.to(DEV), view.to(DEV)
        off = torch.as_tensor(gen.integers(0, 420, (nl, 2)), device=DEV)
        mem = Memory(nl, nh, NS, dtype, setting, symmetric=symmetric)
        last = torch.full((nl, 64, 64), -1, dtype=torch.long, device=DEV)
        block = torch.zeros((nl, 64, 64), dtype=torch.long, device=DEV)
        seen_change = torch.zeros((nl, 64, 64), dtype=torch.bool, device=DEV)   # a write here already differed
        li = torch.arange(nl, device=DEV)[:, None]
        for t in range(T):
            r, c = pos[:, t, :1] + KR, pos[:, t, 1:] + KC
            ok = (r >= 0) & (r < 64) & (c >= 0) & (c < 64)
            rr, cc = r.clamp(0, 63), c.clamp(0, 63)
            b = view[:, t]
            H = mem.hippo(grid(rr, cc, off)) * ok[..., None]
            active += float(((H > 0).sum(-1) * ok).sum()); positions += int(ok.sum())
            torch.cuda.synchronize(); t0 = time.perf_counter()
            pred = mem.read(H).argmax(-1) + 1
            torch.cuda.synchronize(); t1 = time.perf_counter()
            prev, pb, sc = last[li, rr, cc], block[li, rr, cc], seen_change[li, rr, cc]
            gap = t - prev
            for w in WINDOWS:
                a = ok & (prev >= 0) & (gap > w)
                ch = a & (pb != b)
                s = stats[w]
                s["n"] += int(a.sum()); s["last"] += int((a & (pred == pb)).sum()); s["current"] += int((a & (pred == b)).sum())
                s["changed"] += int(ch.sum()); s["changed_current"] += int((ch & (pred == b)).sum())
                s["unchanged"] += int((a & ~ch).sum()); s["unchanged_last"] += int((a & ~ch & (pred == pb)).sum())
                s["written_change"] += int((a & sc).sum()); s["written_change_last"] += int((a & sc & (pred == pb)).sum())
            Y = F.one_hot((b - 1).clamp(0, NS - 1), NS).to(dtype) * ok[..., None]
            torch.cuda.synchronize(); t2 = time.perf_counter()
            mem.write(H, Y)
            torch.cuda.synchronize(); t3 = time.perf_counter()
            write_s += t3 - t2; read_s += t1 - t0; steps += 1
            l_i, k_i = ok.nonzero(as_tuple=True)                           # valid cells only (Codex: clamped
            r_i, c_i = rr[l_i, k_i], cc[l_i, k_i]                          # out-of-map cells collided with edge cells)
            seen_change[l_i, r_i, c_i] |= (prev[l_i, k_i] >= 0) & (block[l_i, r_i, c_i] != b[l_i, k_i])
            last[l_i, r_i, c_i] = t
            block[l_i, r_i, c_i] = b[l_i, k_i]
        max_norm = max(max_norm, mem.max_norm)
        print("batch", b0 // lanes, "T", T, flush=True)
    out = {"nh": nh, "setting": setting, "dtype": str(dtype), "symmetric": symmetric, "lanes": lanes, "episodes": len(eps), "steps": steps,
           "max_w_norm": max_norm, "active_place_cells_per_position": active / max(positions, 1),
           "ms_per_step_write": 1e3 * write_s / steps, "ms_per_step_read": 1e3 * read_s / steps}
    for w, s in stats.items():
        out[f"window_{w}"] = s | {"acc_vs_last_seen": s["last"] / max(s["n"], 1), "acc_vs_current": s["current"] / max(s["n"], 1),
                                  "acc_changed_vs_current": s["changed_current"] / max(s["changed"], 1),
                                  "acc_unchanged": s["unchanged_last"] / max(s["unchanged"], 1),
                                  "acc_after_written_change": s["written_change_last"] / max(s["written_change"], 1)}
    return out


def cost():
    """ms per lane-frame at AP1's 32 lanes: write 63 cells + read 63 cells, content width 98 (the stored cell);
    then World-T3's learned per-write weight through a chunk (forward + backward)."""
    res = {"forward": [], "learned_weight_backward": []}
    torch.manual_seed(0)
    for nh, dtype, lanes in ((342, torch.float32, 32), (1024, torch.float32, 32), (2048, torch.float32, 32),
                             (4096, torch.float32, 16), (342, torch.float64, 32), (1024, torch.float64, 32),
                             (2048, torch.float64, 32)):
        mem = Memory(lanes, nh, 98, dtype, "spatial", symmetric=dtype == torch.float32)
        zero = torch.zeros(lanes, 2, dtype=torch.long, device=DEV)
        Hs = [mem.hippo(grid(torch.randint(0, 64, (lanes, 63), device=DEV), torch.randint(0, 64, (lanes, 63), device=DEV), zero))
              for _ in range(8)]
        Y = torch.randn(lanes, 63, 98, device=DEV, dtype=dtype)
        torch.cuda.reset_peak_memory_stats(); base = torch.cuda.memory_allocated()
        for i in range(2):
            mem.write(Hs[i], Y); mem.read(Hs[i])
        torch.cuda.synchronize(); t0 = time.perf_counter()
        n = 48 if dtype == torch.float32 else 6
        for i in range(n):
            mem.write(Hs[i % 8], Y); mem.read(Hs[i % 8])
        torch.cuda.synchronize()
        ms = 1e3 * (time.perf_counter() - t0) / n
        res["forward"].append({"nh": nh, "dtype": str(dtype), "lanes": lanes, "ms_per_step": ms, "ms_per_lane_frame": ms / lanes,
                               "state_gib": (mem.P.numel() + mem.W.numel()) * mem.P.element_size() / 2 ** 30,
                               "peak_gib_above_base": (torch.cuda.max_memory_allocated() - base) / 2 ** 30})
        print(res["forward"][-1], flush=True)
        del mem, Hs, Y; torch.cuda.empty_cache()
    for nh, lanes, chunk in ((1024, 16, 16), (1024, 16, 32)):
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); base = torch.cuda.memory_allocated()
        mem = Memory(lanes, nh, 98, torch.float32, "spatial", symmetric=True)
        head = torch.nn.Linear(98, 1).to(DEV)
        zero = torch.zeros(lanes, 2, dtype=torch.long, device=DEV)
        H = mem.hippo(grid(torch.randint(0, 64, (lanes, 63), device=DEV), torch.randint(0, 64, (lanes, 63), device=DEV), zero))
        Ys = torch.randn(chunk, lanes, 63, 98, device=DEV)
        torch.cuda.synchronize(); t0 = time.perf_counter()
        loss = 0
        for t in range(chunk):
            w = F.softplus(head(Ys[t]))[..., 0] + 1e-3
            loss = loss + mem.read(H).square().mean()
            mem.write(H, Ys[t], w)
        loss.backward()
        torch.cuda.synchronize()
        res["learned_weight_backward"].append({"nh": nh, "lanes": lanes, "chunk": chunk,
                                               "ms_per_lane_frame": 1e3 * (time.perf_counter() - t0) / (lanes * chunk),
                                               "peak_gib": (torch.cuda.max_memory_allocated() - base) / 2 ** 30})
        print(res["learned_weight_backward"][-1], flush=True)
        del mem, head, H, Ys, loss
    return res


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "recall":
        nh, setting, prec = int(sys.argv[2]), sys.argv[3], sys.argv[4]
        dtype = torch.float64 if prec == "fp64" else torch.float32
        out = recall(nh, setting, dtype, symmetric=prec == "fp32sym")
        name = f"recall_{setting}_{nh}_{prec}"
    else:
        out, name = cost(), "cost"
    (HERE / f"{name}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out), flush=True)
