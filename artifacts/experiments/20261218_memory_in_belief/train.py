"""Phase 3 fine-tune of AP1 world 1 on persistent worlds. Mamba (the whole belief module, AP1's AdamW moments
continued) plus its new read train on AP1's own losses: saccade.train.p1_losses runs unchanged, with perception
returning the archived tokens, frames carrying the re-rendered glimpse crop at the fixation, and the place memory
replaced by the world's learned reader (forward only in that pass). The world's reader trains on its own task:
Phase 2's first-step prediction, on frames drawn from all frames, every periphery cell scored."""

import copy
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import memory_model as MM  # noqa: E402
from memory_model import R, RH, M, CFG, torch  # noqa: E402
from saccade import train as T  # noqa: E402

ROOT = HERE.parents[2]
OUT = HERE / "run"
CACHE = Path.home() / ".cache/saccade_runs/20261218_memory_in_belief"
DC = CFG["data"]
P, S = DC["prefix"], DC["chunk_steps"]
DEV = torch.device("cuda")


def load(check=False):
    ck = torch.load(ROOT / CFG["checkpoint"], map_location="cpu", weights_only=False, mmap=True)
    cfg = copy.deepcopy(ck["cfg"])
    cfg["data"]["streams"] = DC["streams"]
    m = M.M0(cfg).to(DEV)
    m.load_state_dict(ck["model"])
    m.denoiser.checkpoint = cfg["p1"]["activation_checkpointing"]
    o = cfg["optimizer"]
    opt = torch.optim.AdamW(m.param_groups(), lr=o["lr"], betas=tuple(o["betas"]), eps=o["eps"])
    opt.load_state_dict(ck["opt"])                                        # AP1's moments, step 15,625
    m.belief.read = MM.Read().to(DEV)
    for name, p in m.named_parameters():
        p.requires_grad_(name.startswith("belief."))
    oc = CFG["optimizer"]
    decay = [p for n, p in m.belief.read.named_parameters() if n.endswith("weight")]
    rest = [p for n, p in m.belief.read.named_parameters() if not n.endswith("weight")]
    for ps, wd in ((decay, oc["weight_decay"]), (rest, 0.0)):
        opt.add_param_group({"params": ps, "lr": 0.0, "lr_scale": 1.0, "weight_decay": wd, "read": True})
    wc = CFG["world_reader"]
    head = RH.build(wc["arm"], 1812)
    wck = torch.load(ROOT / wc["init"], map_location=DEV, weights_only=False)
    head.load_state_dict(wck["nets"][wc["arm_index"]])
    ref = torch.load(ROOT / wc["init"].replace("chunk_1812_at1152", "final1812"), map_location=DEV, weights_only=True)[wc["arm"]]
    assert all(torch.equal(v, ref[k]) for k, v in head.state_dict().items()), "arm index"
    wopt = torch.optim.AdamW(head.parameters(), lr=wc["lr"], weight_decay=wc["weight_decay"], fused=True)
    wopt.load_state_dict(wck["optim"][wc["arm_index"]])
    for g in wopt.param_groups:
        g["lr"], g["weight_decay"] = wc["lr"], wc["weight_decay"]
    patch(m)
    m.train()
    return m, opt, head, wopt, cfg


def patch(m):
    def perceive(frames, fix):
        Pf = m.perception.stored
        n, L = frames.shape[1], Pf.p.shape[1]
        sl = slice(None) if n == L else slice(P, None) if n == L - P else slice(0, P)
        assert {L: L, L - P: L - P, P: P}.get(n) == n
        return M.Percept(Pf.p[:, sl], Pf.g[:, sl], Pf.v[:, sl], Pf.fix[:, sl])

    m.perception.forward = perceive
    m.denoiser.place.run = lambda state, pos, ts, fix, uid, valid, prefix: m.denoiser.place.current
    memory = m.belief.memory

    def remember(b):
        m.belief.seen = b.detach()
        return memory(b)

    m.belief.memory = remember


class Stream:
    """One world, walked from its first frame in chunks of S new frames after a P-frame prefix."""

    def __init__(self, world, xw, m):
        R.device(xw)
        xw.model = m
        self.world, self.xw, self.z, self.n = world, xw, xw.z, xw.n
        self.bp = torch.zeros(self.n, 256, device=DEV)
        xw.bp = self.bp                                                   # live predicted beliefs, detached
        g, lane = divmod(world, 24)
        self.crop = np.asarray(np.load(CACHE / f"crop{g}.npy", mmap_mode="r")[lane, : self.n])
        self.exp = MM.Experience(xw, self.z)
        f = self.z["first"][: self.n]
        self.start = np.maximum.accumulate(np.where(f, np.arange(self.n), 0))
        self.usable = (np.arange(self.n) - self.start >= 8) & self.z["anchor"][: self.n] & ~self.z["done"][: self.n] \
            & ~self.z["final"][: self.n] & self.z["valid"][: self.n]
        self.t = 0

    def done(self):
        return self.t + S > self.n


def chunk(streams):
    B, L = len(streams), P + S
    ts = np.full((B, L), -1)
    c = {"action": np.zeros((B, L), np.int64), "prev_action": np.full((B, L), -1, np.int64),
         "reward": np.zeros((B, L), np.float32), "terminated": np.zeros((B, L), bool), "first": np.zeros((B, L), bool),
         "episode": np.zeros((B, L), np.int64), "valid": np.zeros((B, L), bool), "fixation": np.ones((B, L, 2), np.int64),
         "ts": np.zeros((B, L), np.int64), "position": np.zeros((B, L, 2), np.int64),
         "frames": np.zeros((B, L, 63, 63, 3), np.uint8)}
    tok = [torch.zeros(B, L, 81, 16, device=DEV), torch.zeros(B, L, 9, 64, device=DEV), torch.zeros(B, L, 8, device=DEV)]
    fix = torch.ones(B, L, 2, dtype=torch.long, device=DEV)
    for b, st in enumerate(streams):
        idx = np.arange(st.t - P, st.t + S)
        ok = idx >= 0
        t = idx[ok]
        ts[b, ok] = t
        z = st.z
        c["action"][b, ok] = z["act"][t]
        c["prev_action"][b, ok] = np.where(z["first"][t], -1, z["act"][np.maximum(t - 1, 0)])
        c["reward"][b, ok], c["terminated"][b, ok], c["first"][b, ok] = z["reward"][t], z["done"][t], z["first"][t]
        c["episode"][b, ok] = st.world * 1000 + z["life"][t]
        c["valid"][b, ok] = z["valid"][t]
        fx = st.xw.raw["fix"][t].astype(np.int64)
        c["fixation"][b, ok] = fx
        c["ts"][b, ok] = t - st.start[t]
        c["position"][b, ok] = z["position"][t]
        for j, (u, (r0, c0)) in enumerate(zip(np.flatnonzero(ok), (fx - 1) * 7)):
            c["frames"][b, u, r0:r0 + 21, c0:c0 + 21] = st.crop[t[j]]
        tt = torch.as_tensor(t, device=DEV)
        uu = torch.as_tensor(np.flatnonzero(ok), device=DEV)
        for a, src in zip(tok, (st.xw.p, st.xw.g, st.xw.v)):
            a[b, uu] = src[tt].float()
        fix[b, uu] = st.xw.fix[tt]
    return c, M.Percept(*tok, fix), ts


def world_step(m, head, wopt, streams, ts, update):
    """Phase 2's training form for the world's reader on frames drawn from all usable frames of this update's chunks:
    8 with the live recent context, 4 cold; the first denoising step from pure noise; every periphery cell scored."""
    wc = CFG["world_reader"]
    rng = np.random.default_rng([DC["order_seed"], update])
    pool = [(b, t) for b, st in enumerate(streams) for t in ts[b, P:] if t >= 0 and st.usable[t]]
    n = wc["present"] + wc["cold"]
    pick = [pool[i] for i in rng.choice(len(pool), n, replace=len(pool) < n)]
    for p in m.belief.parameters():
        p.requires_grad_(False)
    wopt.zero_grad(set_to_none=True)
    total = 0.0
    for role, part in ((0, pick[: wc["present"]]), (1, pick[wc["present"]:])):
        for b in sorted({b for b, _ in part}):
            xw = streams[b].xw
            tl = np.array(sorted(t for bb, t in part if bb == b), dtype=np.int64)
            seed = 7000000 + update * 100 + role * 10 + b
            f = R.memory(xw, tl)
            ctx = R.context(m, xw, f.t, role == 0, seed)
            noise = R.random_noise(len(tl), seed + 110017)
            with T.autocast(DEV, m.cfg):
                head.inputs(f)
                pred, _ = R.predict(m, ctx, f, head, noise)
            mse = (pred - xw.p[f.t].float()).square().mean((-1, -2))
            (mse.sum() / n).backward()
            total += float(mse.sum()) / n
    for p in m.belief.parameters():
        p.requires_grad_(True)
    norm = float(torch.nn.utils.clip_grad_norm_(head.parameters(), wc["grad_clip"], error_if_nonfinite=True))
    wopt.step()
    return total, norm


def schedule(opt, k, total):
    oc, f = CFG["optimizer"], None
    for g in opt.param_groups:
        if g.get("read"):
            w = min((1 + k) / oc["read_warmup"], 1.0)
            u = max(k - oc["read_warmup"], 0) / max(total - oc["read_warmup"], 1)
            g["lr"] = oc["read_lr"] * w * (oc["read_floor"] + (1 - oc["read_floor"]) * 0.5 * (1 + np.cos(np.pi * u)))
        else:
            g["lr"] = oc["belief_lr"] * g["lr_scale"]


def worlds_order(seed, epoch):
    ws = [b * 24 + j for b in DC["train_batches"] for j in range(24)]
    return list(np.random.default_rng([seed, epoch]).permutation(ws))


def main(updates=None, tag="final"):
    OUT.mkdir(exist_ok=True)
    torch.manual_seed(CFG["training"]["world_seed"])
    m, opt, head, wopt, cfg = load()
    total = updates or CFG["training"]["updates"]
    B, micro = DC["streams"], DC["microbatches"]
    queue, epoch = worlds_order(DC["order_seed"], 0), 0
    pool = ThreadPoolExecutor(2)
    pending = []

    def pull():
        nonlocal queue, epoch
        if not queue:
            epoch += 1
            queue = worlds_order(DC["order_seed"], epoch)
        w = queue.pop(0)
        return w, pool.submit(R.data, w)

    def start(w, fut):
        return Stream(w, fut.result(), m)

    pending = [pull() for _ in range(B + 2)]
    streams = [start(*pending.pop(0)) for _ in range(B)]
    carry = m.belief.initial(B, DEV)
    cache = torch.zeros(B, P + 1, cfg["belief"]["width"], device=DEV)
    record = m.record.zero(B, DEV)
    dummy = {"none": torch.zeros(1)}
    log = open(OUT / f"log_{tag}.jsonl", "w")
    first_update = CFG["training"]["first_update"]
    tic = time.time()
    frames = 0
    for k in range(total):
        for b in range(B):
            if streams[b].done():
                pending.append(pull())
                streams[b] = start(*pending.pop(0))
                M.carry_put(carry, [b], m.belief.initial(1, DEV))
                cache[b] = 0
                record[b] = m.record.zero(1, DEV)[0]
        c, Pf, ts = chunk(streams)
        update = first_update + k
        schedule(opt, k, total)
        opt.zero_grad(set_to_none=True)
        boot = T.bootstrap_rows(cfg, CFG["training"]["world_seed"], update)
        logs, stats = [], []
        for rows in np.array_split(np.arange(B), micro):
            r = list(rows)
            m.perception.stored = M.Percept(Pf.p[r], Pf.g[r], Pf.v[r], Pf.fix[r])
            qt = torch.as_tensor(ts[r, P:], device=DEV)
            qv = torch.as_tensor(c["valid"][r, P:], device=DEV)
            m.belief.store = MM.store_context(m.belief, [streams[b].exp for b in r], qt, qv)
            m.denoiser.place.current = MM.WorldReads(head, m.denoiser, [(streams[b].xw, ts[b]) for b in r],
                                                     Pf.fix[r], state=dummy)
            out = T.p1_losses(m, {kk: v[r] for kk, v in c.items()}, M.carry_rows(carry, r), cache[r], None, cfg,
                              boot[r], update, None, record[r], None, dummy)
            terms, c_new, cache_new, rec_new = out[:4]
            ((m.harmoniser(T.groups(terms)) + terms["noise"]) / micro).backward()
            M.carry_put(carry, r, c_new)
            cache[r] = cache_new
            record[r] = rec_new
            seen = m.belief.seen
            for i, b in enumerate(r):
                ok = ts[b] >= 0
                streams[b].bp[torch.as_tensor(ts[b][ok], device=DEV)] = seen[i, torch.as_tensor(np.flatnonzero(ok), device=DEV)].float()
            st_ = m.belief.store.stats
            qmask = qv[:, None].float()
            stats.append({key: float((v * qmask).sum() / (qmask.sum() * v.shape[1]).clamp(min=1)) for key, v in st_.items()})
            logs.append({kk: float(v.detach()) for kk, v in terms.items()})
            frames += int(qv.sum())
        m.belief.store = None
        wl, wn = world_step(m, head, wopt, streams, ts, k)
        gn = float(torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"] if p.grad is not None],
                                                  CFG["optimizer"]["grad_clip"], error_if_nonfinite=True))
        opt.step()
        for st in streams:
            st.t += S
        if k % 10 == 0 or k == total - 1:
            rec = {"k": k, "update": update, "frames": frames, "out_norm": float(m.belief.read.out.weight.norm()),
                   "grad_norm": gn, "world_loss": wl, "world_grad": wn,
                   **{kk: float(np.mean([l[kk] for l in logs])) for kk in logs[0]},
                   **{kk: float(np.mean([s[kk] for s in stats])) for kk in stats[0]},
                   "worlds": [int(st.world) for st in streams], "sec": (time.time() - tic) / (k + 1),
                   "peak_gib": torch.cuda.max_memory_allocated() / 2**30}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(json.dumps({kk: (round(v, 5) if isinstance(v, float) else v) for kk, v in rec.items() if kk != "worlds"}), flush=True)
        if (k + 1) % CFG["training"]["save_every"] == 0 or k == total - 1:
            torch.save({"belief": m.belief.state_dict(), "harmoniser": m.harmoniser.state_dict(),
                        "world_reader": head.state_dict(), "opt": opt.state_dict(), "wopt": wopt.state_dict(), "k": k},
                       OUT / f"{tag}_{k + 1}.pt")
    log.close()


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else None
    main(n, sys.argv[2] if len(sys.argv) > 2 else "final")
