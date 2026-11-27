"""Does letting each drawn cell choose its own frames remove the competition? (11-27, the element the literature has
and every learned fetch here lacked.)

Mixture of Contexts: "each query dynamically selects a few informative chunks". DecMem: "Blocks with the top-k scores
are chosen to represent the fine-grained memory context C_t,i for q_t,i". Landmark: "For each token, we compute the
attention score for all the tokens in the k highest scoring blocks". Every learned fetch here chose ONE set of 4 frames
per drawn frame, shared by all 63 map cells, from frame-level facts that include age.

**The world:** the score split's at update 2000, frozen, its cache on. The requests, noise, levels and cell kinds are
window_audit.py's.

**The pool:** 16 distinct frames per drawn frame (E1..E8, the best entering, newest first on ties; N1..N4, the newest
not in E; X1..X4, random others).

**Reads:**
- E4;
- mix (N1, N2, E1, E2);
- E8;
- pool16: all 16 frames to every cell, the read's own attention choosing;
- pool16_route4 and pool16_route2: each drawn cell keeps its top 4 (or 2) frames by the read's own content + place
  affinity, the logsumexp over the frame's cells averaged over heads (world.py den.route_k, the explicit read).

Output run/pool_audit.json.

    MAMBA_DETERMINISTIC=1 LOC_DEVICE=cuda JAX_PLATFORMS=cpu PYTHONPATH=$PWD .venv/bin/python -m \
        artifacts.experiments.20261127_gumbel_fetch.pool_audit
"""
import importlib, json, os, sys, time
from pathlib import Path

import numpy as np
import torch

CA = importlib.import_module("artifacts.experiments.20261127_gumbel_fetch.credit_audit")
SD = importlib.import_module("artifacts.experiments.20261126_frame_read.score_diag")
W, FR, PL, PR, S2, D, M, TR = CA.W, CA.FR, CA.PL, CA.PR, CA.S2, CA.D, CA.M, CA.TR
DEV, SB, MAP = CA.DEV, CA.SB, CA.MAP
RUN = CA.RUN
CHUNKS, WARM = int(os.environ.get("WA_CHUNKS", 9)), int(os.environ.get("WA_WARM", 4))
LEVELS = CA.LEVELS
GROUP, SUBSET = CA.GROUP, CA.SUBSET
# pool slots: 0-7 E1..E8, 8-11 N1..N4 (newest not in E), 12-15 X1..X4 (random others)
PINS = {"E4": ([0, 1, 2, 3], 0), "mix": ([8, 9, 0, 1], 0), "E8": (list(range(8)), 0), "pool16": (list(range(16)), 0),
        "pool16_route4": (list(range(16)), 4), "pool16_route2": (list(range(16)), 2)}
SETTINGS = [("right", k_) for k_ in PINS]
KINDS = ("hud", "previous_still", "previous_moved", "memory", "new")


def build_pool(mem, b, t, xq, unc_now=None):
    """The 16 distinct pool frames [Q, 16], their validity, the facts and memory cells."""
    Fm = max(int(t.max()), 1)
    f, ok, mc = mem.facts(b, t, xq, Fm, unc_now, memcell=True)
    Q, Wd = len(b), max(Fm, 16)
    ninf = -float("inf")
    okf = torch.zeros(Q, Wd, dtype=torch.bool, device=DEV); okf[:, :Fm] = ok

    def ranked(v, taken):
        vv = torch.full((Q, Wd), ninf, device=DEV); vv[:, :Fm] = v
        vv = vv.masked_fill(~okf | taken, ninf)
        sv, si = vv.flip(-1).sort(dim=-1, descending=True, stable=True)
        return Wd - 1 - si, torch.isfinite(sv)
    taken = torch.zeros(Q, Wd, dtype=torch.bool, device=DEV)
    ei, eo = ranked(f[..., 0].float(), taken); E, Eo = ei[:, :8], eo[:, :8]
    taken.scatter_(1, E, Eo | taken.gather(1, E))
    ni, no = ranked(torch.arange(Fm, device=DEV, dtype=torch.float)[None].expand(Q, -1), taken); N, No = ni[:, :4], no[:, :4]
    taken.scatter_(1, N, No | taken.gather(1, N))
    gen = torch.Generator(device=DEV).manual_seed(int(t.sum()) % 2 ** 31)
    xi, xo = ranked(torch.rand(Q, Fm, device=DEV, generator=gen), taken); X, Xo = xi[:, :4], xo[:, :4]
    frames = torch.cat([E, N, X], 1); fok = torch.cat([Eo, No, Xo], 1)
    frames = torch.where(fok, frames, torch.zeros_like(frames)).clamp(max=Fm - 1)
    return frames, fok, f, mc, Fm


def pool_fetch(mem, side):
    @torch.no_grad()
    def fetch(score, b, t, xq, belief, k, explore=0, g=None, unc_now=None):
        frames, fok, f, mc, Fm = build_pool(mem, b, t, xq, unc_now)
        cov, _ = SD.cover_of(mem, b, t, xq, Fm)
        kind, _ = SD.kinds_of(cov, t)
        for i in range(len(b)):
            side[(int(b[i]), int(t[i]))] = kind[i].cpu()
        facts = torch.gather(f, 1, frames[..., None].expand(-1, -1, FR.NF)) * fok[..., None]
        c, fth, kok = mem.content(b, frames, fok)
        return {"content": c.half(), "fth": fth.float(), "facts": facts.float(), "kok": kok, "xq": xq.float(),
                "belief": belief.half(), "frames": frames, "fok": fok, "memcell": mc}
    return fetch


def panel_fetch():
    """FrameMemory.fetch for readings: the 16-frame pool whatever k."""
    @torch.no_grad()
    def fetch(self, score, b, t, xq, belief, k, explore=0, gen=None, unc_now=None):
        frames, fok, f, mc, Fm = build_pool(self, b, t, xq, unc_now)
        facts = torch.gather(f, 1, frames[..., None].expand(-1, -1, FR.NF)) * fok[..., None]
        c, fth, kok = self.content(b, frames, fok)
        return {"content": c.half(), "fth": fth.float(), "facts": facts.float(), "kok": kok, "xq": xq.float(),
                "belief": belief.half(), "frames": frames, "fok": fok, "memcell": mc}
    return fetch


def main(world):
    assert os.environ.get("MAMBA_DETERMINISTIC") == "1"
    W.RUN = CA.SPLIT
    model, cfg, parts = W.load_world(2000)
    ck = torch.load(S2.P15, map_location=DEV, weights_only=False)
    d, P = cfg["data"], cfg["data"]["context_prefix"]
    den = model.denoiser
    den.fetch_mask = lambda pin: pin["logm"]
    Bd = W.belief_dim(cfg)
    model.gaze_forecast = None
    model.eval()
    rel = FR.relations(parts)
    cells = rel["cells"]
    nW = rel["nW"]
    sc = cfg["edm"]["shortcut"]
    k = sc["k_max"]; step = k.bit_length() - 1
    split = D.load_split(cfg)
    streams = PR.PosStreams(split["train"], d["streams"], P, seed=ck["world_seed"], targets_offsets=D.frame_offsets(split["train"]))
    streams.load_state(ck["streams"])
    spos, start = PR.label_positions(split["train"])
    carry, cache, record = ck["carry"], ck["cache"].to(DEV), ck["record"].to(DEV)
    sb = FR.ChunkMemory(parts, d["streams"], split["train"], spos, start, Bd)
    sb.K = 16
    sb.cache = FR.empty_pin((d["streams"], 16), 16, nW, Bd)
    side = {}
    sb.mem.fetch = pool_fetch(sb.mem, side)
    ramp = {s: sc["ramp"][0] * s / k + sc["ramp"][1] for s in LEVELS}
    noise_gen = torch.Generator(device=DEV)
    perm = torch.tensor([2, 0, 3, 1]) + (P - 4)                           # the shuffled order of the last 4 context frames
    AUD, rows_out = {}, []
    t0 = time.time()

    def forward(xw, noise, s, pin, aux):
        pa, mem_, fx, ep, va, mot = aux
        n = xw[0].shape[0]
        sig = torch.full((n, P + 1), sc["context_signal"], device=DEV, dtype=torch.long); sig[:, -1] = s
        frac = sig.float() / k
        bc = lambda z, y: z.reshape(*z.shape, *[1] * (y.ndim - 2))
        zn = tuple((1 - bc(frac, a)) * v + bc(frac, a) * a for a, v in zip(xw, noise))
        code = M.shortcut_code(sig, torch.full_like(sig, step), k)
        den.place_input = pin
        den.motion_input = mot
        with TR.autocast(DEV, cfg):
            out = den(zn, (code, code), pa, mem_, fx, ep, va)
        return ((out[0][:, -1].float() - xw[0][:, -1].float()) ** 2).sum(-1)   # [n, 81]

    def context(mode, xw, noise, aux, pin):
        """The window inputs with the target's temporal context replaced (the target frame itself unchanged)."""
        pa, mem_, fx, ep, va, mot = aux
        n = xw[0].shape[0]
        if mode == "right":
            return xw, noise, aux, pin
        if mode == "off":
            va2 = va.clone(); va2[:, :-1] = False
            return xw, noise, (pa, mem_, fx, ep, va2, mot), pin
        if mode == "wrong":
            src = torch.roll(torch.arange(n, device=DEV), n // 2)
            ctxi = torch.arange(P + 1, device=DEV) < P
        else:                                                            # shuffled: the last 4 context frames permuted
            src = torch.arange(n, device=DEV)
            order = torch.arange(P + 1); order[P - 4:P] = perm
            order = order.to(DEV)

        def swap(z):
            if mode == "wrong":
                return torch.where(ctxi.reshape(1, -1, *[1] * (z.ndim - 2)), z[src], z)
            return z[:, order]
        xw2 = [swap(z) for z in xw]; noise2 = [swap(z) for z in noise]
        mem2 = tuple(swap(z) for z in mem_) if isinstance(mem_, tuple) else swap(mem_)
        ep2 = swap(ep).clone(); ep2[:] = ep[:, -1:]                      # one episode, so the window admits the frames
        aux2 = (swap(pa), mem2, swap(fx), ep2, swap(va), swap(mot))
        pin2 = {key: (swap(v) if torch.is_tensor(v) and v.dim() >= 2 and v.shape[1] == P + 1 else v) for key, v in pin.items()}
        return xw2, noise2, aux2, pin2

    def audit_subset(choices, pin, mot_all, x0, prev_action, memory, fix, episode, valid):
        b_, t_ = (torch.tensor(z, device=DEV) for z in zip(*choices))
        win = t_[:, None] + torch.arange(-P, 1, device=DEV)
        get = lambda a: a[b_[:, None], win]
        xw = [get(z) for z in x0]
        mem_ = tuple(get(z) for z in memory) if isinstance(memory, tuple) else get(memory)
        mot = get(mot_all)
        aux = (get(prev_action), mem_, get(fix), get(episode), get(valid), mot)
        q = {key: get(v) for key, v in pin.items()}
        q["content"] = q["content"].float()
        n = len(b_)
        ts = AUD["ts"]
        kinds = torch.stack([side[(int(AUD["rows"][int(b)]), int(ts[int(b), int(t)]))] for b, t in choices])   # [n, nW]
        moved = (mot.abs().sum(-1) > 0).any(1).cpu()                     # the camera moved within the window
        masks = {"previous_still": (kinds == 0) & ~moved[:, None], "previous_moved": (kinds == 0) & moved[:, None],
                 "memory": kinds == 1, "new": kinds == 2}
        res = {"n": n, "counts": {kn: m.sum(-1) for kn, m in masks.items()}}
        for s in LEVELS:
            noise_gen.manual_seed(int(1_000_003 * AUD["u"] + 1009 * AUD["mi"] + s))
            noise = [torch.randn(z.shape, device=DEV, generator=noise_gen) for z in xw]
            errs = {}
            with torch.no_grad():
                for cm, pk in SETTINGS:
                    slots, rk = PINS[pk]
                    p = CA.window_pin(q, slots, len(slots))
                    p = {key: (v[:, :, :len(slots)] if key in CA.FIELDS + ("logm", "gumbel") else v) for key, v in p.items()}
                    p["gumbel"] = p["logm"]
                    den.route_k, den.mem_explicit = rk, bool(rk)
                    xw2, noise2, aux2, p2 = context(cm, xw, noise, aux, p)
                    e = forward(xw2, noise2, s, p2, aux2).cpu()          # [n, 81]
                    den.route_k, den.mem_explicit = 0, False
                    ew = e[:, cells.cpu()]
                    r = {"hud": e[:, MAP:].sum(-1)}
                    for kn, m in masks.items():
                        r[kn] = (ew * m).sum(-1)
                    errs[f"{cm}|{pk}"] = r
            res[s] = {"errs": errs, "ramp": ramp[s]}
        rows_out.append(res)

    def audit(dd, x0, prev_action, memory, fix, episode, valid, sc_, bootstrap, start_, levels=None, noise=None):
        pin, mot_all = den.place_input, den.motion_input
        n_, L = pin["fok"].shape[:2]
        good = pin["fok"].all(-1) & valid & torch.as_tensor(AUD["epids"] >= 0, device=DEV)
        choices = [(b, t) for b in range(n_) for t in range(P + 2, L, 5) if bool(good[b, t]) and (int(AUD["rows"][b]), int(AUD["ts"][b, t])) in side]
        for a in range(0, len(choices), SUBSET):
            audit_subset(choices[a:a + SUBSET], pin, mot_all, x0, prev_action, memory, fix, episode, valid)
        den.place_input, den.motion_input = pin, mot_all
        return torch.zeros_like(valid, dtype=torch.float32)

    old_loss = M.shortcut_loss
    base_u, micro = ck["state"]["update"], SB["micro_batches_at_64"]
    gen = torch.Generator(device=DEV)
    for u in range(1, CHUNKS + 1):
        chunk = streams.next(64)
        side.clear()
        with torch.no_grad():
            with TR.autocast(DEV, cfg):
                Pc = model.perception(torch.as_tensor(chunk["frames"], device=DEV), torch.as_tensor(chunk["fixation"], device=DEV))
            bel = W.beliefs(model, chunk, carry, cache, record, cfg, np.array_split(np.arange(d["streams"]), W.BELIEF_GROUPS), Pc)
            gen.manual_seed(SB["explore_seed"] + base_u + u)
            pin, motion = sb.feats(chunk, Pc, bel, den.mem_score, gen, k=16, explore=0)
        del Pc, bel
        boot = TR.bootstrap_rows(cfg, ck["world_seed"], base_u + u)
        for mi, rows in enumerate(np.array_split(np.arange(d["streams"]), micro)):
            AUD.update(u=u, mi=mi, epids=chunk["ep_index"][rows], ts=chunk["ts"][rows], rows=rows)
            M.shortcut_loss = audit if u > WARM else (lambda *a, **kw: torch.zeros_like(a[6], dtype=torch.float32))
            den.place_input = W.select(pin, torch.as_tensor(rows, device=DEV))
            den.motion_input = motion[rows]
            try:
                with torch.no_grad():
                    _, c_new, cache_new, rec_new = TR.p1_losses(model, D.select(chunk, rows), M.carry_rows(carry, rows), cache[rows],
                                                                None, cfg, boot[rows], base_u + u, None, record[rows], None)
            finally:
                M.shortcut_loss = old_loss
            M.carry_put(carry, rows, c_new)
            cache[rows], record[rows] = cache_new, rec_new
            den.place_input = den.place_sub = None
        print("chunk", u, "requests", sum(r["n"] for r in rows_out), f"{time.time() - t0:.0f} s", flush=True)
    summarise(rows_out, world)


def summarise(rows, world):
    out = {"world": world, "requests": int(sum(r["n"] for r in rows)), "settings": [f"{a}|{b}" for a, b in SETTINGS]}
    names = out["settings"]
    tot = {nm: {kn: torch.cat([sum(r[s]["ramp"] * r[s]["errs"][nm][kn] for s in LEVELS) for r in rows]).numpy() for kn in KINDS} for nm in names}
    lvl = {nm: {kn: {s: torch.cat([r[s]["errs"][nm][kn] for r in rows]).numpy() for s in LEVELS} for kn in KINDS} for nm in names}
    rng = np.random.default_rng(0)
    N = len(tot[names[0]]["hud"])
    idx = rng.integers(0, N, size=(2000, N))
    ref = "right|E4"
    for nm in names:
        o = {}
        for kn in KINDS + ("map_all", "all"):
            if kn == "map_all":
                a = sum(tot[nm][k_] for k_ in KINDS[1:]); b = sum(tot[ref][k_] for k_ in KINDS[1:])
            elif kn == "all":
                a = sum(tot[nm][k_] for k_ in KINDS); b = sum(tot[ref][k_] for k_ in KINDS)
            else:
                a, b = tot[nm][kn], tot[ref][kn]
            d_ = a - b
            bs = [d_[i].sum() / max(b[i].sum(), 1e-9) for i in idx]
            o[kn] = [float(d_.sum() / max(b.sum(), 1e-9)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
        o["by_level_all"] = {str(s): float(sum((lvl[nm][k_][s] - lvl[ref][k_][s]).sum() for k_ in KINDS) / max(sum(lvl[ref][k_][s].sum() for k_ in KINDS), 1e-9)) for s in LEVELS}
        out[nm] = o
    cnt = {kn: int(sum(r["counts"][kn].sum() for r in rows)) for kn in KINDS[1:]}
    out["map_cell_counts"] = cnt
    (RUN / "pool_audit.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main("split")
