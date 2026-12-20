"""Stages B/C (PLAN.md): joint fine-tune of AP1 world 1 on the law corpus, continuing its optimizer. Phase 3's train.py
(Stream, chunk, patch; AP1's p1_losses unchanged) with: belief, denoiser, outcome, TSP and pixels trainable; the world
reader frozen (no own-task step); place injection into physical tokens only; AP1's context code (step 3).

    PYTHONPATH=. MAMBA_DETERMINISTIC=1 python train.py control|oracle [updates]
"""

import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from importlib import import_module
from pathlib import Path
import numpy as np
import yaml

os.environ.setdefault("JAX_PLATFORMS", "cpu")                           # the law tables import JAX; keep it off the GPU
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "artifacts/experiments/20261218_memory_in_belief"))
import train as TR                                                       # noqa: E402  Phase 3
from memory_model import R, RH, M, torch  # noqa: E402
from saccade import train as T  # noqa: E402

CFG = yaml.safe_load((HERE / "config.yaml").read_text())
CO = import_module("artifacts.experiments.20261220_law_demand.corpus")
DM = import_module("artifacts.experiments.20261220_law_demand.demand")
OUT, DEV = HERE / "run", TR.DEV
DC = CFG["data"]
R.RUN = CO.DATA
RH.layout.RUN = CO.DATA
TR.CACHE = CO.CROPS
CODE = M.shortcut_code
M.shortcut_code = lambda s, e, k: CODE(s, 3 if (s, e, k) == (7, 2, 8) else e, k)   # AP1's 7/8 context code
assert M.shortcut_code(7, 2, 8) == 34 and M.shortcut_code(6, 2, 8) == 24
assert (TR.P, TR.S) == (DC["prefix"], DC["chunk_steps"])


def law_vector(world):
    g, lane = divmod(world, 24)
    rules = json.loads((CO.DATA / f"batch{g}.json").read_text())["rules"][lane]
    return np.array([(rules.get(k, DM.L.LAWS[k][0]) - DM.L.LAWS[k][0]) / (max(DM.GRID[k]) - min(DM.GRID[k]))
                     for k in CO.LAWSET], np.float32)


_embed = M.Belief.percept_embed


def percept_embed(self, P, record=None):                                 # oracle arm: the law enters every percept token
    e = _embed(self, P, record)
    if getattr(self, "law", None) is not None:
        e = e + self.oracle(self.law.to(e.dtype))[:, None, :].to(e.dtype)
    return e


M.Belief.percept_embed = percept_embed


def load(arm):
    ck = torch.load(ROOT / CFG["checkpoint"], map_location="cpu", weights_only=False, mmap=True)
    cfg = ck["cfg"]
    cfg["data"]["streams"] = DC["streams"]
    m = M.M0(cfg).to(DEV)
    m.load_state_dict(ck["model"])
    m.denoiser.checkpoint = cfg["p1"]["activation_checkpointing"]
    o = cfg["optimizer"]
    opt = torch.optim.AdamW(m.param_groups(), lr=o["lr"], betas=tuple(o["betas"]), eps=o["eps"])
    opt.load_state_dict(ck["opt"])                                       # AP1's moments, step 15,625
    keep = tuple(f"{p}." for p in CFG["training"]["trainable"])
    for name, p in m.named_parameters():
        p.requires_grad_(name.startswith(keep))
    m.belief.read, m.belief.store, m.belief.law, m.belief.oracle = None, None, None, None
    new = []
    if arm == "oracle":
        m.belief.oracle = torch.nn.Linear(len(CO.LAWSET), cfg["belief"]["width"], bias=False).to(DEV)
        torch.nn.init.zeros_(m.belief.oracle.weight)
        new = list(m.belief.oracle.parameters())
    oc = CFG["optimizer"]
    if new:
        opt.add_param_group({"params": new, "lr": 0.0, "lr_scale": 1.0, "weight_decay": oc["weight_decay"], "new": True})
    head = RH.build("no_belief", 1812)
    head.load_state_dict(torch.load(ROOT / CFG["world_reader"]["phase3"], map_location=DEV, weights_only=False)["world_reader"])
    head.to(DEV).eval().requires_grad_(False)
    TR.patch(m)
    inject = m.denoiser.place.inject                                     # physical tokens only (fine tokens zeroed)
    m.denoiser.place.inject = lambda i, z, r: inject(i, z, torch.cat([r[:, :, :81], r[:, :, 81:90] * 0, r[:, :, 90:]], 2))
    m.train()
    return m, opt, head, cfg


def schedule(opt, k, total):
    oc = CFG["optimizer"]
    for g in opt.param_groups:
        if g.get("new"):
            w = min((1 + k) / oc["new_warmup"], 1.0)
            u = max(k - oc["new_warmup"], 0) / max(total - oc["new_warmup"], 1)
            g["lr"] = oc["new_lr"] * w * (oc["new_floor"] + (1 - oc["new_floor"]) * 0.5 * (1 + np.cos(np.pi * u)))
        else:
            g["lr"] = oc["backbone_lr"] * g["lr_scale"]


def worlds_order(seed, epoch):
    ws = [b * 24 + j for b in DC["train_batches"] for j in range(24)]
    return list(np.random.default_rng([seed, epoch]).permutation(ws))


def trainable_state(m):
    keep = tuple(f"{p}." for p in CFG["training"]["trainable"])
    return {k: v for k, v in m.state_dict().items() if k.startswith(keep)}


def main(arm, updates=None):
    OUT.mkdir(exist_ok=True)
    torch.manual_seed(CFG["training"]["world_seed"])
    m, opt, head, cfg = load(arm)
    total = updates or CFG["training"]["updates"]
    B, micro = DC["streams"], DC["microbatches"]
    queue, epoch = worlds_order(DC["order_seed"], 0), 0
    pool = ThreadPoolExecutor(2)

    def pull():                                                          # Phase 3's prefetch
        nonlocal queue, epoch
        if not queue:
            epoch += 1
            queue = worlds_order(DC["order_seed"], epoch)
        w = queue.pop(0)
        return w, pool.submit(R.data, w)

    pending = [pull() for _ in range(B + 2)]
    streams = []
    for _ in range(B):
        w, fut = pending.pop(0)
        streams.append(TR.Stream(w, fut.result(), m))
    laws = torch.tensor(np.stack([law_vector(st.world) for st in streams]), device=DEV)
    carry = m.belief.initial(B, DEV)
    cache = torch.zeros(B, TR.P + 1, cfg["belief"]["width"], device=DEV)
    record = m.record.zero(B, DEV)
    dummy = {"none": torch.zeros(1)}
    log = open(OUT / f"log_{arm}.jsonl", "w")
    first_update, tic, frames = CFG["training"]["first_update"], time.time(), 0
    params = [p for g in opt.param_groups for p in g["params"] if p.requires_grad]
    for k in range(total):
        for b in range(B):
            if streams[b].done():
                pending.append(pull())
                w, fut = pending.pop(0)
                streams[b] = TR.Stream(w, fut.result(), m)
                laws[b] = torch.tensor(law_vector(w), device=DEV)
                M.carry_put(carry, [b], m.belief.initial(1, DEV))
                cache[b] = 0
                record[b] = m.record.zero(1, DEV)[0]
        c, Pf, ts = TR.chunk(streams)
        update = first_update + k
        schedule(opt, k, total)
        opt.zero_grad(set_to_none=True)
        boot = T.bootstrap_rows(cfg, CFG["training"]["world_seed"], update)
        logs = []
        for rows in np.array_split(np.arange(B), micro):
            r = list(rows)
            m.perception.stored = M.Percept(Pf.p[r], Pf.g[r], Pf.v[r], Pf.fix[r])
            m.belief.law = laws[r] if m.belief.oracle is not None else None
            m.denoiser.place.current = TR.MM.WorldReads(head, m.denoiser, [(streams[b].xw, ts[b]) for b in r],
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
            logs.append({kk: float(v.detach()) for kk, v in terms.items()})
            frames += int(c["valid"][r, TR.P:].sum())
        gn = float(torch.nn.utils.clip_grad_norm_([p for p in params if p.grad is not None], CFG["optimizer"]["grad_clip"],
                                                  error_if_nonfinite=True))
        opt.step()
        for st in streams:
            st.t += TR.S
        if k % 10 == 0 or k == total - 1:
            rec = {"k": k, "update": update, "frames": frames, "grad_norm": gn,
                   **{kk: float(np.mean([lg[kk] for lg in logs])) for kk in logs[0]},
                   "oracle_norm": float(m.belief.oracle.weight.norm()) if m.belief.oracle is not None else 0.0,
                   "worlds": [int(st.world) for st in streams], "sec": (time.time() - tic) / (k + 1),
                   "peak_gib": torch.cuda.max_memory_allocated() / 2**30}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(json.dumps({kk: (round(v, 5) if isinstance(v, float) else v) for kk, v in rec.items() if kk != "worlds"}), flush=True)
        if (k + 1) % CFG["training"]["save_every"] == 0 or k == total - 1:
            torch.save({"model": trainable_state(m), "oracle": m.belief.oracle.state_dict() if m.belief.oracle is not None else None,
                        "harmoniser": m.harmoniser.state_dict(), "opt": opt.state_dict(), "k": k, "arm": arm},
                       OUT / f"{arm}_{k + 1}.pt")
    log.close()


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else None)
