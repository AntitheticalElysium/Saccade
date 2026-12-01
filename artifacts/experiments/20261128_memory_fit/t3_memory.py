"""Will World-T3's memory fit AP1? Part 2, its memory on real episodes (GPU, no model trained).

World-T3 (arXiv 2610.17434, Sec. 3.2.2, App. C.3) as written:
- one key-value pair per generated block when it leaves the recent window: k = phi_K(raymap), v = phi_V(clean hidden
  state); phi(k) = gelu(W1 k); W2 solved by recursive least squares on the weighted ridge objective (Eq. 3-4),
  lambda 1e-3, P0 = I / lambda, base readout W2^(0); read m = W2 phi(k_target) at the target pose (Eq. 5).
Adapted only where our architecture differs:
- the block is one frame (our generation unit); the window is W = 8 (the native temporal reach) or 2;
- the pose is our learned location code (decision 6; the raymap of a translating top-down camera is a function of the
  position alone): k = [cos theta, sin theta], theta = W_code . position, from the trained place-memory code;
- phi_K, W1, phi_V, w and W2^(0) are learned in World-T3 and nothing is trained here: W1 is nn.Linear's default
  initialisation, w = 1, W2^(0) = 0, and the value is the view's true blocks (63 cells x 16, one-hot), the stand-in
  for a learned value that must let the world redraw the view.
Blocks (the user's option): the nine view-aligned blocks of the granularity test, keyed by placement and shape, value
the block's cells (up to 9 x 16); nine writes per evicted frame.
Modes:
  recall view|block D fp32sym|fp64   recall of true blocks at archived revisits whose exact key is stored
  cost                               ms per stream-frame at AP1's 32 streams, 8 denoiser layers each with a memory
                                     (World-T3 puts one in every layer), and the learned write weight's backward
"""
import importlib, json, sys, time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

HM = importlib.import_module("artifacts.experiments.20261128_memory_fit.memory")
VW = importlib.import_module("artifacts.experiments.20261128_memory_fit.views")
HERE = Path(__file__).resolve().parent
DEV, LAM, NS, WINDOWS, LAYERS = HM.DEV, 1e-3, HM.NS, (2, 8), 8
KR, KC = HM.KR, HM.KC
BLOCK = torch.as_tensor(VW.BLOCK, device=DEV)
ANCH = torch.as_tensor([VW.ANCHOR[b] for b in range(9)], device=DEV)
SHAPE = torch.as_tensor([VW.SHAPE[b] for b in range(9)], device=DEV)
SLOT = torch.zeros(63, dtype=torch.long, device=DEV)                   # a cell's index inside its block
for b in range(9):
    SLOT[BLOCK == b] = torch.arange(int((BLOCK == b).sum()), device=DEV)


def code_frequencies():
    import os
    os.environ.setdefault("LOC_DEVICE", "cpu")
    PL = importlib.import_module("artifacts.experiments.20261125_place_memory.place")
    return PL.load()["code"].W.detach().float().to(DEV)                  # [32, 2], phases per world cell


class T3Memory:
    def __init__(self, lanes, D, dk, dv, dtype, symmetric, seed=0):
        torch.manual_seed(seed)
        self.W1 = torch.nn.Linear(dk, D, bias=False).weight.detach().to(DEV, dtype)
        self.P = torch.eye(D, device=DEV, dtype=dtype).repeat(lanes, 1, 1) / LAM
        self.W2 = torch.zeros(lanes, dv, D, device=DEV, dtype=dtype)
        self.symmetric, self.dtype = symmetric, dtype

    def phi(self, k):
        return F.gelu(k.to(self.dtype) @ self.W1.T)

    def write(self, Phi, V, w=None):
        """Phi [L, r, D], V [L, r, dv]; zero rows are no-ops. Eq. 4 for r writes at once (the same minimiser)."""
        PH = self.P @ Phi.transpose(1, 2)
        S = Phi @ PH
        S = S + torch.diag_embed(torch.ones_like(S[..., 0]) if w is None else 1 / w)
        K = torch.linalg.solve(S, PH.transpose(1, 2)).transpose(1, 2)
        self.W2 = self.W2 + (V - Phi @ self.W2.transpose(1, 2)).transpose(1, 2) @ K.transpose(1, 2)
        self.P = self.P - K @ PH.transpose(1, 2)
        if self.symmetric:
            self.P = 0.5 * (self.P + self.P.transpose(1, 2))

    def read(self, Phi):
        return Phi @ self.W2.transpose(1, 2)


def key(theta_w, rows, cols, shape=None):
    th = torch.stack([rows, cols], -1).to(theta_w.dtype) @ theta_w.T
    k = torch.cat([torch.cos(th), torch.sin(th)], -1)
    return k if shape is None else torch.cat([k, F.one_hot(shape, 2).to(k.dtype)], -1)


def recall(unit, D, prec):
    dtype = torch.float64 if prec == "fp64" else torch.float32
    Wc = code_frequencies()
    eps = HM.episodes()
    lanes = 32
    stats = {w: dict(need_frames=0, exact_frames=0, cells=0, keyed=0, keyed_last=0, written_change=0,
                     written_change_last=0) for w in WINDOWS}
    t_write = t_read = 0.0
    steps = 0
    for w in WINDOWS:
        for b0 in range(0, len(eps), lanes):
            batch = eps[b0:b0 + lanes]
            nl, T = len(batch), max(len(p) for p, _ in batch)
            pos = torch.full((nl, T, 2), -1000, dtype=torch.long)
            view = torch.zeros((nl, T, 63), dtype=torch.long)
            alive = torch.zeros((nl, T), dtype=torch.bool)
            for i, (p, v) in enumerate(batch):
                pos[i, :len(p)] = torch.as_tensor(p); view[i, :len(p)] = torch.as_tensor(v.reshape(len(v), -1).astype(np.int64))
                alive[i, :len(p)] = True
            pos, view, alive = pos.to(DEV), view.to(DEV), alive.to(DEV)
            if unit == "view":
                mem = T3Memory(nl, D, 64, 63 * NS, dtype, prec == "fp32sym")
            else:
                mem = T3Memory(nl, D, 66, 9 * NS, dtype, prec == "fp32sym")
            last = torch.full((nl, 64, 64), -1, dtype=torch.long, device=DEV)
            blk = torch.zeros((nl, 64, 64), dtype=torch.long, device=DEV)
            seen_change = torch.zeros((nl, 64, 64), dtype=torch.bool, device=DEV)
            stored_pose = torch.zeros((nl, 64, 64), dtype=torch.bool, device=DEV)
            stored_block = torch.zeros((nl, 2, 72, 72), dtype=torch.bool, device=DEV)   # anchors offset by +4
            li = torch.arange(nl, device=DEV)[:, None]
            for t in range(T):
                e = t - w - 1
                if e >= 0:                                              # frame e leaves the recent window
                    ok_e = alive[:, e]
                    pe = pos[:, e].clamp(0, 63)
                    r, c = pe[:, :1] + KR, pe[:, 1:] + KC
                    inb = (r >= 0) & (r < 64) & (c >= 0) & (c < 64)
                    onehot = F.one_hot((view[:, e] - 1).clamp(0, NS - 1), NS).to(dtype) * inb[..., None]
                    torch.cuda.synchronize(); t0 = time.perf_counter()
                    if unit == "view":
                        Phi = mem.phi(key(Wc, pe[:, :1], pe[:, 1:])) * ok_e[:, None, None]
                        mem.write(Phi, onehot.reshape(nl, 1, 63 * NS) * ok_e[:, None, None])
                    else:
                        ar, ac = pe[:, :1] + ANCH[:, 0], pe[:, 1:] + ANCH[:, 1]          # [L, 9]
                        Phi = mem.phi(key(Wc, ar, ac, SHAPE.expand(nl, 9))) * ok_e[:, None, None]
                        vals = torch.zeros(nl, 9, 9, NS, device=DEV, dtype=dtype)
                        vals[:, BLOCK, SLOT] = onehot
                        mem.write(Phi, vals.reshape(nl, 9, 9 * NS) * ok_e[:, None, None])
                    torch.cuda.synchronize(); t_write += time.perf_counter() - t0
                    l_e = ok_e.nonzero()[:, 0]
                    stored_pose[l_e, pe[l_e, 0], pe[l_e, 1]] = True
                    for b in range(9):
                        stored_block[l_e, SHAPE[b], pe[l_e, 0] + ANCH[b, 0] + 4, pe[l_e, 1] + ANCH[b, 1] + 4] = True
                ok_t = alive[:, t]
                pt = pos[:, t].clamp(0, 63)
                r, c = pt[:, :1] + KR, pt[:, 1:] + KC
                inb = ((r >= 0) & (r < 64) & (c >= 0) & (c < 64)) & ok_t[:, None]
                rr, cc = r.clamp(0, 63), c.clamp(0, 63)
                prev, pb, sc = last[li, rr, cc], blk[li, rr, cc], seen_change[li, rr, cc]
                arch = inb & (prev >= 0) & (t - prev > w)
                need = arch.any(-1)
                torch.cuda.synchronize(); t0 = time.perf_counter()
                if unit == "view":
                    exact = stored_pose[torch.arange(nl, device=DEV), pt[:, 0], pt[:, 1]] & need
                    pred = mem.read(mem.phi(key(Wc, pt[:, :1], pt[:, 1:]))).reshape(nl, 63, NS).argmax(-1) + 1
                    keyed = arch & exact[:, None]
                else:
                    ar, ac = pt[:, :1] + ANCH[:, 0], pt[:, 1:] + ANCH[:, 1]
                    have = stored_block[li, SHAPE.expand(nl, 9), ar + 4, ac + 4]                  # [L, 9]
                    out = mem.read(mem.phi(key(Wc, ar, ac, SHAPE.expand(nl, 9)))).reshape(nl, 9, 9, NS)
                    pred = out[:, BLOCK, SLOT].argmax(-1) + 1                                     # [L, 63]
                    keyed = arch & have[:, BLOCK]
                    exact = stored_pose[torch.arange(nl, device=DEV), pt[:, 0], pt[:, 1]] & need
                torch.cuda.synchronize(); t_read += time.perf_counter() - t0
                steps += 1
                s = stats[w]
                s["need_frames"] += int(need.sum()); s["exact_frames"] += int(exact.sum())
                s["cells"] += int(arch.sum()); s["keyed"] += int(keyed.sum()); s["keyed_last"] += int((keyed & (pred == pb)).sum())
                s["written_change"] += int((keyed & sc).sum()); s["written_change_last"] += int((keyed & sc & (pred == pb)).sum())
                l_i, k_i = inb.nonzero(as_tuple=True)
                r_i, c_i = rr[l_i, k_i], cc[l_i, k_i]
                bt = view[:, t]
                seen_change[l_i, r_i, c_i] |= (prev[l_i, k_i] >= 0) & (blk[l_i, r_i, c_i] != bt[l_i, k_i])
                last[l_i, r_i, c_i] = t
                blk[l_i, r_i, c_i] = bt[l_i, k_i]
            print("window", w, "batch", b0 // lanes, "T", T, flush=True)
    out = {"unit": unit, "D": D, "precision": prec, "episodes": len(eps), "steps": steps,
           "ms_per_step_write_32_lanes": 1e3 * t_write / steps, "ms_per_step_read_32_lanes": 1e3 * t_read / steps}
    for w, s in stats.items():
        out[f"window_{w}"] = s | {"exact_pose_frames_share": s["exact_frames"] / max(s["need_frames"], 1),
                                  "keyed_cells_share": s["keyed"] / max(s["cells"], 1),
                                  "acc_keyed_vs_last_seen": s["keyed_last"] / max(s["keyed"], 1),
                                  "acc_after_written_change": s["written_change_last"] / max(s["written_change"], 1)}
    return out


def cost():
    """Per stream-frame at 32 streams, one memory per denoiser layer (8): views write rank 1 and read 1 query;
    blocks write rank 9 and read 9. Values d_v in {256, 1024} (World-T3 projects m back to the backbone width; ours
    is 256). Then the learned per-write weight trained through the update (views)."""
    res = {"forward": [], "learned_weight_backward": [], "learned_key_and_weight_backward": []}
    for unit, r in (("view", 1), ("block", 9)):
        for D in (256, 512, 1024, 2048):
            for dv in (256, 1024):
                state32 = LAYERS * 32 * (D * D + dv * D) * 4 / 2 ** 30
                lanes = 32 if state32 < 2.0 else 8                      # larger states are timed on 8 streams
                torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); base = torch.cuda.memory_allocated()
                mems = [T3Memory(lanes, D, 64, dv, torch.float32, True, seed=l) for l in range(LAYERS)]
                ks = [torch.randn(lanes, r, 64, device=DEV) for _ in range(8)]
                V = torch.randn(lanes, r, dv, device=DEV)
                def step(i):
                    for m in mems:
                        Phi = m.phi(ks[i % 8]); m.write(Phi, V); m.read(Phi)
                for i in range(2):
                    step(i)
                torch.cuda.synchronize(); t0 = time.perf_counter()
                n = 24
                for i in range(n):
                    step(i)
                torch.cuda.synchronize()
                ms = 1e3 * (time.perf_counter() - t0) / n
                res["forward"].append({"unit": unit, "D": D, "dv": dv, "layers": LAYERS, "timed_streams": lanes,
                                       "ms_per_stream_frame": ms / lanes, "state_gib_at_32_streams": state32,
                                       "peak_gib_above_base": (torch.cuda.max_memory_allocated() - base) / 2 ** 30})
                print(res["forward"][-1], flush=True)
                del mems, ks, V
    for D, dv, lanes_b, chunk in ((512, 256, 16, 32), (1024, 256, 16, 32), (1024, 256, 16, 64)):
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); base = torch.cuda.memory_allocated()
        mems = [T3Memory(lanes_b, D, 64, dv, torch.float32, True, seed=l) for l in range(LAYERS)]
        head = torch.nn.Linear(dv, 1).to(DEV)
        V = torch.randn(chunk, lanes_b, 1, dv, device=DEV)
        ks = torch.randn(chunk, lanes_b, 1, 64, device=DEV)
        torch.cuda.synchronize(); t0 = time.perf_counter()
        loss = 0
        for t in range(chunk):
            w = F.softplus(head(V[t]))[..., 0] + 1e-3
            for m in mems:
                Phi = m.phi(ks[t])
                loss = loss + m.read(Phi).square().mean()
                m.write(Phi, V[t], w)
        loss.backward()
        torch.cuda.synchronize()
        res["learned_weight_backward"].append({"unit": "view", "D": D, "dv": dv, "layers": LAYERS, "lanes": lanes_b, "chunk": chunk,
                                               "ms_per_stream_frame": 1e3 * (time.perf_counter() - t0) / (lanes_b * chunk),
                                               "peak_gib": (torch.cuda.max_memory_allocated() - base) / 2 ** 30})
        print(res["learned_weight_backward"][-1], flush=True)
        del mems, head, V, ks, loss
    # World-T3 also trains the key projection W1 (and the encoders) through the update: the keys then need gradients,
    # so autograd keeps the D x D state at every write. Measured on short chunks to read the per-step memory.
    for D, chunk in ((512, 8), (1024, 4), (1024, 8)):
        lanes_b, dv = 16, 256
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); base = torch.cuda.memory_allocated()
        try:
            mems = [T3Memory(lanes_b, D, 64, dv, torch.float32, True, seed=l) for l in range(LAYERS)]
            for m in mems:
                m.W1.requires_grad_(True)
            head = torch.nn.Linear(dv, 1).to(DEV)
            V = torch.randn(chunk, lanes_b, 1, dv, device=DEV)
            ks = torch.randn(chunk, lanes_b, 1, 64, device=DEV)
            torch.cuda.synchronize(); t0 = time.perf_counter()
            loss = 0
            for t in range(chunk):
                w = F.softplus(head(V[t]))[..., 0] + 1e-3
                for m in mems:
                    Phi = m.phi(ks[t])
                    loss = loss + m.read(Phi).square().mean()
                    m.write(Phi, V[t], w)
            loss.backward()
            torch.cuda.synchronize()
            row = {"D": D, "dv": dv, "layers": LAYERS, "lanes": lanes_b, "chunk": chunk,
                   "ms_per_stream_frame": 1e3 * (time.perf_counter() - t0) / (lanes_b * chunk),
                   "peak_gib": (torch.cuda.max_memory_allocated() - base) / 2 ** 30}
        except torch.OutOfMemoryError:
            row = {"D": D, "dv": dv, "layers": LAYERS, "lanes": lanes_b, "chunk": chunk, "oom": True}
        res["learned_key_and_weight_backward"].append(row)
        print(row, flush=True)
        mems = head = V = ks = loss = None
    return res


if __name__ == "__main__":
    if sys.argv[1] == "recall":
        unit, D, prec = sys.argv[2], int(sys.argv[3]), sys.argv[4]
        out, name = recall(unit, D, prec), f"t3_recall_{sys.argv[2]}_{D}_{prec}"
    else:
        out, name = cost(), "t3_cost"
    (HERE / f"{name}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out), flush=True)
