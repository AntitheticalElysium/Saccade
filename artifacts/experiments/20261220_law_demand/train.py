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
M.shortcut_code = lambda s, e, k: CODE(s, 3 if isinstance(e, int) and (s, e, k) == (7, 2, 8) else e, k)   # AP1's 7/8
                                                                         # context code; AP1's own tensor levels untouched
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


def timing(age):
    """Codex's 20261220_retrieval/readers.timing: 16 log-spaced frequencies from pi to pi / 2048 per step, sin and cos."""
    rate = torch.exp(torch.arange(16, device=age.device) * (-np.log(2048) / 15)) * np.pi
    a = age.float()[..., None] * rate
    return torch.cat([a.sin(), a.cos()], -1)


class Read(TR.MM.Read):
    """Stage C's read (spec in PLAN.md, written after Stage B): Phase 3's read with (1) an output map without bias, at
    zero (no constant offset: the eye's failure in 20261220_joint_init); (2) half of every head's value channels starting
    as the difference of the two observations (W_after = -W_before; Codex 20261220_joint_init PAYLOAD); (3) unit-norm
    queries and keys (Henry et al. 2020) plus a learned function of each entry's age (Shaw et al. 2018; Codex's timing
    basis, projection at zero); (4) the entry's age in its answer (an episode's "when"), map at zero; (5) the belief at
    encoding in its answer (EYE_AND_MEMORY.md stores it with each encounter; retrieval as reinstatement of the state at
    encoding: Howard & Kahana 2002; MERLIN stores its posterior), map at zero."""

    def __init__(self):
        super().__init__()
        self.v = torch.nn.Linear(TR.MM.EVIDENCE + 256, self.H * self.dv)
        with torch.no_grad():
            self.v.weight[:, TR.MM.EVIDENCE:] = 0
        self.out = torch.nn.Linear(self.H * self.dv, 256, bias=False)
        torch.nn.init.zeros_(self.out.weight)
        obs = TR.MM.OBS
        with torch.no_grad():
            w = self.v.weight.view(self.H, self.dv, -1)
            w[:, self.dv // 2:, obs:2 * obs] = -w[:, self.dv // 2:, :obs]
        self.when_q = torch.nn.Linear(self.H * self.dk, self.H * 32, bias=False)
        self.when_v = torch.nn.Linear(32, self.H * self.dv, bias=False)
        for lin in (self.when_q, self.when_v):
            torch.nn.init.zeros_(lin.weight)

    def forward(self, h, x0, s):
        F = torch.nn.functional
        q = self.q(torch.cat([h[:, ::2], x0[:, ::2]], -1)).float().unflatten(-1, (self.H, self.dk))
        k = self.k(s.key_in).float().unflatten(-1, (self.H, self.dk))
        v = self.v(s.val_in).float().unflatten(-1, (self.H, self.dv))
        d = self.dk ** 0.5
        z = torch.einsum("bshd,behd->bhse", F.normalize(q, dim=-1) * d, F.normalize(k, dim=-1) * d) / d
        phi = timing(s.age).to(torch.bfloat16)                           # [B, S, E, 32]
        ut = self.when_q(q.flatten(-2)).unflatten(-1, (self.H, 32))
        z = z + torch.einsum("bshf,bsef->bhse", ut.to(torch.bfloat16), phi).float()
        ok = s.mask[:, None]
        zs = z[:, : self.soft].masked_fill(~ok, -torch.inf)
        empty = self.null(q.flatten(-2)).float().permute(0, 2, 1)[..., None]
        soft = torch.cat([zs, empty], -1).softmax(-1)
        zb = z[:, self.soft:].double()
        sp = F.softplus(zb).masked_fill(~ok, 0.0)
        later = sp.flip(-1).cumsum(-1).flip(-1) - sp
        stick = (F.logsigmoid(zb) - later).exp().masked_fill(~ok, 0.0)
        w = torch.cat([soft[..., :-1], stick.float()], 1)
        s.stats = {"empty_soft": soft[..., -1].detach(), "empty_stick": (1 - stick.sum(-1)).float().detach(),
                   "earlier_life": (w * s.earlier[:, None]).sum(-1).detach()}
        ans = torch.einsum("bhse,behd->bshd", w, v)
        when = torch.einsum("bhse,bsef->bshf", w.to(torch.bfloat16), phi).float()          # mean age code per head
        ans = ans + torch.einsum("bshf,hdf->bshd", when, self.when_v.weight.view(self.H, self.dv, 32))
        res = self.out(ans.flatten(-2).to(h.dtype)).to(h.dtype)
        s.stats["residual"] = (res.float().norm(dim=-1) / h[:, ::2].float().norm(dim=-1).clamp(min=1e-6))[:, None].detach()
        return torch.stack([res, torch.zeros_like(res)], 2).flatten(1, 2)


def store(belief, exps, qt, qv, beliefs):
    """Phase 3's store_context plus each entry's age at each query (frames since its second observation) and its belief
    at encoding: the live predicted belief after that second observation (frame i + 2's prior, detached; zero until its
    chunk has been computed, identically in training and evaluation)."""
    s = TR.MM.store_context(belief, exps, qt, qv)
    E = s.mask.shape[-1]
    held = torch.zeros(*s.val_in.shape[:2], 256, device=qt.device, dtype=s.val_in.dtype)
    for b, bp in enumerate(beliefs):
        if bp is not None:
            k = min(E, len(bp) - 2)
            held[b, :k] = bp[2:k + 2].to(held.dtype)
    s.val_in = torch.cat([s.val_in, held], -1)
    stamp = torch.arange(1, E + 1, device=qt.device, dtype=torch.float32)
    s.age = (qt.clamp(min=0).float()[..., None] - stamp).clamp(min=0) * s.mask
    return s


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
    if arm == "read":
        m.belief.read = Read().to(DEV)
        new = list(m.belief.read.parameters())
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
            if m.belief.read is not None:
                m.belief.store = store(m.belief, [streams[b].exp for b in r], torch.as_tensor(ts[r, TR.P:], device=DEV),
                                       torch.as_tensor(c["valid"][r, TR.P:], device=DEV), [streams[b].bp for b in r])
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
                   **({f"read_{kk}": float(v.float().mean()) for kk, v in m.belief.store.stats.items()} if m.belief.read is not None else {}),
                   "worlds": [int(st.world) for st in streams], "sec": (time.time() - tic) / (k + 1),
                   "peak_gib": torch.cuda.max_memory_allocated() / 2**30}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(json.dumps({kk: (round(v, 5) if isinstance(v, float) else v) for kk, v in rec.items() if kk != "worlds"}), flush=True)
        if (k + 1) % CFG["training"]["save_every"] == 0 or k == total - 1:
            torch.save({"model": trainable_state(m), "oracle": m.belief.oracle.state_dict() if m.belief.oracle is not None else None,
                        "read": m.belief.read.state_dict() if m.belief.read is not None else None,
                        "harmoniser": m.harmoniser.state_dict(), "opt": opt.state_dict(), "k": k, "arm": arm},
                       OUT / f"{arm}_{k + 1}.pt")
    log.close()


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else None)
