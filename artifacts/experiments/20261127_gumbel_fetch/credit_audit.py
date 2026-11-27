"""Why does first-order selection credit disagree with what a fetch actually does? (the user, 11-27: "I want to understand
why Gumbel is failing; and test CLaRa too ... we need to understand it instead of papering-away the difference").

**The world:** the score split's at update 2000, frozen, on stage B's training streams. For a drawn frame, the
reference fetch R is the starting rule's top 4 (entering share, newest first on ties), and context frames read their
own R. There are five candidates not in R:
- the starting rule's fifth;
- the read's own score's best ("shared", its recency choice);
- the frame with the most view share;
- two frames drawn uniformly.

A request is the target frame with its 8 context frames, every 5th frame of the chunk with all nine slots filled.

**The ground truth, finite** (no gradient; the same noise within a request and level):
- **replace:** R's fourth swapped for candidate i (Codex's counterfactual, his `credit`);
- **include:** candidate i added as a fifth frame at mask m in {0.25, 0.5, 1}. The mask is Gumbel Reranking's
  multiplicative attention mask, eq. 7: log m added to the frame's logits.

**First-order estimates of the replacement,** from one backward at R. The five candidates sit in the pool at
m = 1e-3, so the gradient sees them; their effect on the forward is negligible.
- **Gumbel Reranking (the mask derivative):** dL/dM_i at M_i ~ 0 minus dL/dM_R4 at 1, i.e. M_i from 0 to 1 and R4
  from 1 to 0, linearised. This is what the relaxed mask's gradient carries to the scores.
- **CLaRa (straight-through top-k):** Z = Z_hard + Z_soft − SG(Z_soft), and the slot's input is Z M (its eq. 3.5-3.6).
  So dL/dZ_i is the gradient on the slot's inputs dotted with candidate i's inputs. The estimate is that gradient,
  dotted with (candidate i − R4): content tokens, location code and facts.
  - A frame's presence (which cells it holds) is binary and isn't a continuous input. The straight-through mixture
    keeps R4's, so CLaRa can't see a cell that R4 doesn't show. That's reported, not patched.
- **Codex's suggestion:** the read's output recomputed exactly with candidate i in R4's slot, minus the reference
  read's, dotted with the loss gradient at the read's output (first-order only after the read).

**Loss:** the flow error on the target frame's periphery at signal levels 0, 2, 4, 6, weighted by G1's ramp
0.9 tau + 0.1. It is split into memory world cells (`memcell`) and the rest.

Output run/credit_audit.pt (every request) and run/credit_audit.json (the summary).

    MAMBA_DETERMINISTIC=1 LOC_DEVICE=cuda JAX_PLATFORMS=cpu PYTHONPATH=$PWD .venv/bin/python -m \
        artifacts.experiments.20261127_gumbel_fetch.credit_audit
"""
import importlib, json, os, sys, time
from pathlib import Path

import numpy as np
import torch

W = importlib.import_module("artifacts.experiments.20261126_frame_read.world")
FR, PL, PR, S2, D, M, TR = W.FR, W.PL, W.PR, W.S2, W.D, W.M, W.TR
DEV, SB, MAP = W.DEV, W.SB, W.MAP
HERE = Path(__file__).resolve().parent
RUN = HERE / os.environ.get("CA_RUN", "run")
SPLIT = HERE.parent / "20261126_score_split" / "run"
CHUNKS, WARM = int(os.environ.get("CA_CHUNKS", 14)), int(os.environ.get("CA_WARM", 4))
LEVELS = (0, 2, 4, 6)
EPS = 1e-3
MASKS = (0.25, 0.5, 1.0)
NC = 5                                                                   # candidates
FIELDS = ("content", "fth", "facts", "kok", "frames", "fok")
GROUP = int(os.environ.get("CA_GROUP", 144))                             # windows per no-gradient forward (memory)
SUBSET = int(os.environ.get("CA_SUBSET", 24))                            # requests per gradient pass (memory)
REF = os.environ.get("CA_REF", "entering")   # "recent": R = the 4 newest frames (the drifted fetch), candidates below
CAND = ("prior_fifth", "shared_best", "view_best", "random_a", "random_b") if REF == "entering" else \
    ("newest_fifth", "entering_best", "entering_second", "view_best", "random")
OUTN = "credit_audit" if REF == "entering" else "credit_audit_recent"


def audit_fetch(mem, gen):
    """FrameMemory.fetch's signature: the slots [R1..R4, prior 5th, shared best, view best, random, random]."""
    @torch.no_grad()
    def fetch(score, b, t, xq, belief, k, explore=0, g=None, unc_now=None):
        Fm = max(int(t.max()), 1)
        f, ok, mc = mem.facts(b, t, xq, Fm, unc_now, memcell=True)
        Q = len(b)
        ninf = -float("inf")
        pr = (f[..., 0].float() if REF == "entering" else torch.arange(Fm, device=DEV, dtype=torch.float)[None].expand(Q, -1)).masked_fill(~ok, ninf)
        sv, si = pr.flip(-1).sort(dim=-1, descending=True, stable=True)  # the read's own tie-break: newest first
        si = Fm - 1 - si
        if Fm < 9:
            pad = 9 - Fm
            sv = torch.cat([sv, torch.full((Q, pad), ninf, device=DEV)], -1); si = torch.cat([si, torch.zeros(Q, pad, dtype=si.dtype, device=DEV)], -1)
        taken = torch.zeros(Q, max(Fm, 9), dtype=torch.bool, device=DEV)
        R = si[:, :5]
        okR = torch.isfinite(sv[:, :5])
        taken[:, :Fm].scatter_(1, R.clamp(max=Fm - 1), okR)
        okf = torch.zeros(Q, max(Fm, 9), dtype=torch.bool, device=DEV); okf[:, :Fm] = ok
        sh = torch.full((Q, max(Fm, 9)), ninf, device=DEV); sh[:, :Fm] = score(f, belief).float()
        vw = torch.full((Q, max(Fm, 9)), ninf, device=DEV); vw[:, :Fm] = f[..., 1].float()
        en = torch.full((Q, max(Fm, 9)), ninf, device=DEV); en[:, :Fm] = f[..., 0].float()
        picks, oks = [R, ], [okR]
        for pri in ((sh, vw, None, None) if REF == "entering" else (en, en, vw, None)):
            p = torch.rand(Q, max(Fm, 9), device=DEV, generator=gen) if pri is None else pri
            p = p.masked_fill(~okf | taken, ninf)
            j = p.argmax(1, keepdim=True)
            o = torch.isfinite(torch.gather(p, 1, j))
            picks.append(j); oks.append(o)
            taken.scatter_(1, j, o | taken.gather(1, j))
        frames = torch.cat(picks, 1)[:, :9]; fok = torch.cat(oks, 1)[:, :9]
        frames = torch.where(fok, frames, torch.zeros_like(frames)).clamp(max=Fm - 1)
        facts = torch.gather(f, 1, frames[..., None].expand(-1, -1, FR.NF)) * fok[..., None]
        c, fth, kok = mem.content(b, frames, fok)
        return {"content": c.half(), "fth": fth.float(), "facts": facts.float(), "kok": kok, "xq": xq.float(),
                "belief": belief.half(), "frames": frames, "fok": fok, "memcell": mc}
    return fetch


def window_pin(q, slots, K, logm_target=None):
    """Window pins [n, P+1, K, ...]: context frames read R1..R4, the target frame the given slots of its nine."""
    out = {}
    n, Lw = q["fok"].shape[:2]
    for key, v in q.items():
        if key not in FIELDS:
            out[key] = v
            continue
        z = torch.zeros((n, Lw, K) + v.shape[3:], dtype=v.dtype, device=v.device)
        z[:, :-1, :4] = v[:, :-1, :4]
        z[:, -1, :len(slots)] = v[:, -1, slots]
        out[key] = z
    lm = torch.zeros(n, Lw, K, device=DEV)
    if logm_target is not None:
        lm[:, -1, :len(slots)] = logm_target
    out["logm"] = lm
    out["gumbel"] = lm                                                   # world.py's hook: s + den.fetch_mask(pin)
    return out


def main():
    assert os.environ.get("MAMBA_DETERMINISTIC") == "1"
    RUN.mkdir(parents=True, exist_ok=True)
    W.RUN = SPLIT
    model, cfg, parts = W.load_world(2000)
    ck = torch.load(S2.P15, map_location=DEV, weights_only=False)
    d, P = cfg["data"], cfg["data"]["context_prefix"]
    den = model.denoiser
    den.fetch_mask = lambda pin: pin["logm"]
    Bd = W.belief_dim(cfg)
    model.gaze_forecast = None
    model.train()                                                        # only to enable activation checkpointing
    den.checkpoint = True
    rel = FR.relations(parts)
    cells = rel["cells"]
    sc = cfg["edm"]["shortcut"]
    k = sc["k_max"]; step = k.bit_length() - 1
    split = D.load_split(cfg)
    streams = PR.PosStreams(split["train"], d["streams"], P, seed=ck["world_seed"], targets_offsets=D.frame_offsets(split["train"]))
    streams.load_state(ck["streams"])
    spos, start = PR.label_positions(split["train"])
    carry, cache, record = ck["carry"], ck["cache"].to(DEV), ck["record"].to(DEV)
    sb = FR.ChunkMemory(parts, d["streams"], split["train"], spos, start, Bd)
    sb.K = 9
    sb.cache = FR.empty_pin((d["streams"], 16), 9, rel["nW"], Bd)
    pgen = torch.Generator(device=DEV).manual_seed(20261127)
    sb.mem.fetch = audit_fetch(sb.mem, pgen)
    embed = den.embed
    CAP = {}

    def embed_capture(x, memory, fix):                                   # the read's output's gradient (Codex's estimate)
        if CAP.get("on"):
            pin = den.place_input
            den.place_input = None
            tok0, _ = embed(x, memory, fix)
            den.place_input = pin
            CAP["cell0"] = tok0[:, -1:, :MAP].detach()
            tok, ang = embed(x, memory, fix)
            if tok.requires_grad:
                tok.register_hook(lambda g: CAP.setdefault("g", []).append(g[:, -1:, :MAP].float().detach()))
            return tok, ang
        return embed(x, memory, fix)
    den.embed = embed_capture
    ramp = {s: sc["ramp"][0] * s / k + sc["ramp"][1] for s in LEVELS}
    rows_out = []
    noise_gen = torch.Generator(device=DEV)
    t0 = time.time()

    def forward(xw, noise, s, pin, reps, aux):
        """The windows' periphery error at the target frame [reps * n, 81] for one level (target signal s)."""
        pa, mem_, fx, ep, va, mot = aux
        n = xw[0].shape[0]
        rep = lambda z: z.repeat((reps,) + (1,) * (z.ndim - 1))
        sig = torch.full((n, P + 1), sc["context_signal"], device=DEV, dtype=torch.long); sig[:, -1] = s
        frac = sig.float() / k
        bc = lambda z, y: z.reshape(*z.shape, *[1] * (y.ndim - 2))
        zn = tuple((1 - bc(frac, a)) * v + bc(frac, a) * a for a, v in zip(xw, noise))
        code = M.shortcut_code(sig, torch.full_like(sig, step), k)
        den.place_input = pin
        den.motion_input = rep(mot)
        with TR.autocast(DEV, cfg):
            out = den(tuple(rep(z) for z in zn), (rep(code), rep(code)), rep(pa), tuple(rep(z) for z in mem_) if isinstance(mem_, tuple) else rep(mem_),
                      rep(fx), rep(ep), rep(va))
        return ((out[0][:, -1].float() - rep(xw[0][:, -1].float())) ** 2).sum(-1)   # [reps n, 81]

    def stack_pins(pins):
        return {key: (torch.cat([p[key] for p in pins]) if torch.is_tensor(pins[0][key]) else pins[0][key]) for key in pins[0]}

    def audit(dd, x0, prev_action, memory, fix, episode, valid, sc_, bootstrap, start_, levels=None, noise=None):
        pin, mot_all = den.place_input, den.motion_input
        n_, L = pin["fok"].shape[:2]
        good = pin["fok"].all(-1) & valid
        epids = AUD["epids"]
        choices = [(b, t) for b in range(n_) for t in range(P + 2, L, 5) if bool(good[b, t]) and epids[b, t] >= 0]
        for a in range(0, len(choices), SUBSET):
            audit_subset(choices[a:a + SUBSET], pin, mot_all, x0, prev_action, memory, fix, episode, valid)
        den.place_input, den.motion_input = pin, mot_all
        return torch.zeros_like(valid, dtype=torch.float32)

    def audit_subset(choices, pin, mot_all, x0, prev_action, memory, fix, episode, valid):
        b_, t_ = (torch.tensor(z, device=DEV) for z in zip(*choices))
        win = t_[:, None] + torch.arange(-P, 1, device=DEV)
        get = lambda a: a[b_[:, None], win]
        xw = [get(z) for z in x0]
        mem_ = tuple(get(z) for z in memory) if isinstance(memory, tuple) else get(memory)
        aux = (get(prev_action), mem_, get(fix), get(episode), get(valid), get(mot_all))
        q = {key: get(v) for key, v in pin.items()}
        q["content"] = q["content"].float()
        mc = q["memcell"][:, -1]                                         # [n, nW] the target's memory cells
        n = len(b_)
        res = {"memory_cells": mc.sum(-1).cpu(), "facts": q["facts"][:, -1].cpu(), "frames": q["frames"][:, -1].cpu()}
        base = list(range(4))
        for s in LEVELS:
            noise_gen.manual_seed(int(1_000_003 * AUD["u"] + 1009 * AUD["mi"] + s))
            noise = [torch.randn(z.shape, device=DEV, generator=noise_gen) for z in xw]
            # finite: the reference, the replacements, the inclusions (no gradient)
            fin = []
            with torch.no_grad():
                variants = [("ref", window_pin(q, base, 4))] + [(f"replace_{i}", window_pin(q, [0, 1, 2, 4 + i], 4)) for i in range(NC)]
                for i in range(NC):
                    for m in MASKS:
                        lm = torch.tensor([0.0, 0, 0, 0, float(np.log(m))], device=DEV)
                        variants.append((f"include_{i}_{m}", window_pin(q, [0, 1, 2, 3, 4 + i], 5, lm)))
                errs = {}
                for K in (4, 5):
                    vs = [(nm, p) for nm, p in variants if p["fok"].shape[2] == K]
                    per = max(1, GROUP // max(n, 1))
                    for a in range(0, len(vs), per):
                        grp = vs[a:a + per]
                        e = forward(xw, noise, s, stack_pins([p for _, p in grp]), len(grp), aux)
                        for j, (nm, _) in enumerate(grp):
                            ej = e[j * n:(j + 1) * n]
                            errs[nm] = torch.stack([ej.sum(-1), (ej[:, cells] * mc).sum(-1)], -1).cpu()   # [n, 2] all, memory
            # first-order: one pass at R with the candidates in the pool at m = EPS
            lm = torch.tensor([0.0] * 4 + [float(np.log(EPS))] * NC, device=DEV)
            gp = window_pin(q, list(range(9)), 9, lm)
            leaves = {}
            for key in ("logm", "content", "fth", "facts"):
                gp[key] = gp[key].float().detach().requires_grad_(True); leaves[key] = gp[key]
            gp["gumbel"] = gp["logm"]
            CAP.clear(); CAP["on"] = True
            with torch.enable_grad():
                e = forward(xw, noise, s, gp, 1, aux)
                tot = e.sum(-1); memv = (e[:, cells] * mc).sum(-1)
                grads = {}
                for name, lossv in (("all", tot.sum()), ("memory", memv.sum())):
                    g = torch.autograd.grad(lossv, [leaves[k_] for k_ in ("logm", "content", "fth", "facts")], retain_graph=name == "all")
                    grads[name] = g
            CAP["on"] = False
            gtok = CAP["g"]                                                # [all, memory] grads at the read's output, target frame
            cell0 = CAP["cell0"]
            # Codex: the read's output for each candidate in R4's slot, exact, then linear
            with torch.no_grad():
                tgt = lambda p: {key: (v[:, -1:] if torch.is_tensor(v) and v.dim() >= 2 and v.shape[1] == P + 1 else v) for key, v in p.items()}
                with TR.autocast(DEV, cfg):
                    o_ref = den.read_out(cell0, tgt(window_pin(q, base, 4))).float()
                    o_alt = [den.read_out(cell0, tgt(window_pin(q, [0, 1, 2, 4 + i], 4))).float() for i in range(NC)]
            est = {}
            for name, gi in (("all", 0), ("memory", 1)):
                g_lm, g_ct, g_fth, g_facts = grads[name]
                dM = g_lm[:, -1] / torch.exp(lm)                           # dL/dM per slot [n, 9]
                est[f"gumbel_{name}"] = (dM[:, 4:] - dM[:, 3:4]).cpu()
                ct, fth, fa = gp["content"].detach(), gp["fth"].detach(), gp["facts"].detach()
                cl = []
                for i in range(NC):
                    dc = (ct[:, -1, 4 + i] - ct[:, -1, 3]); df = fth[:, -1, 4 + i] - fth[:, -1, 3]; dfa = fa[:, -1, 4 + i] - fa[:, -1, 3]
                    cl.append((g_ct[:, -1, 3] * dc).sum((-1, -2)) + (g_fth[:, -1, 3] * df).sum(-1) + (g_facts[:, -1, 3] * dfa).sum(-1))
                est[f"clara_{name}"] = torch.stack(cl, -1).cpu()
                est[f"codex_{name}"] = torch.stack([((oa - o_ref) * gtok[gi]).sum((-1, -2, -3)) for oa in o_alt], -1).cpu()
                est[f"dM_incl_{name}"] = dM[:, 4:].cpu()                   # the inclusion derivative alone
            res[s] = {"finite": errs, "est": est, "ramp": ramp[s]}
            del gp, leaves, grads
        rows_out.append(res)

    AUD = {}
    old_loss = M.shortcut_loss
    base_u, micro = ck["state"]["update"], SB["micro_batches_at_64"]
    gen = torch.Generator(device=DEV)
    for u in range(1, CHUNKS + 1):
        chunk = streams.next(64)
        with torch.no_grad():
            with TR.autocast(DEV, cfg):
                Pc = model.perception(torch.as_tensor(chunk["frames"], device=DEV), torch.as_tensor(chunk["fixation"], device=DEV))
            bel = W.beliefs(model, chunk, carry, cache, record, cfg, np.array_split(np.arange(d["streams"]), W.BELIEF_GROUPS), Pc)
            gen.manual_seed(SB["explore_seed"] + base_u + u)
            pin, motion = sb.feats(chunk, Pc, bel, den.mem_score, gen, k=9, explore=0)
        del Pc, bel
        boot = TR.bootstrap_rows(cfg, ck["world_seed"], base_u + u)
        for mi, rows in enumerate(np.array_split(np.arange(d["streams"]), micro)):
            AUD.update(u=u, mi=mi, epids=chunk["ep_index"][rows])
            sub = W.select(pin, torch.as_tensor(rows, device=DEV))
            M.shortcut_loss = audit if u > WARM else (lambda *a, **kw: torch.zeros_like(a[6], dtype=torch.float32))
            den.place_input = sub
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
        print("chunk", u, "requests", sum(len(r["memory_cells"]) for r in rows_out), f"{time.time() - t0:.0f} s", flush=True)
        torch.save(rows_out, RUN / f"{OUTN}.pt")
    summarise(rows_out)


def summarise(rows):
    """Within-request agreement of each estimate with the finite replacement effect, by cell group, and the inclusion
    curves' shape."""
    def cat(fn):
        return torch.cat([fn(r) for r in rows])
    fin_rep = {}
    for g, gi in (("all", 0), ("memory", 1)):
        fin_rep[g] = cat(lambda r: sum(r[s]["ramp"] * torch.stack([r[s]["finite"][f"replace_{i}"][:, gi] - r[s]["finite"]["ref"][:, gi] for i in range(NC)], -1) for s in LEVELS))
    est = {}
    for nm in ("gumbel", "clara", "codex"):
        for g in ("all", "memory"):
            est[f"{nm}_{g}"] = cat(lambda r: sum(r[s]["ramp"] * r[s]["est"][f"{nm}_{g}"] for s in LEVELS))
    mcount = cat(lambda r: r["memory_cells"]).float()
    out = {"requests": int(len(mcount)), "with_memory_cells": int((mcount > 0).sum()), "candidates": CAND, "levels": LEVELS}

    def within_corr(a, b, sel):
        a, b = a[sel], b[sel]
        ac, bc = a - a.mean(1, keepdim=True), b - b.mean(1, keepdim=True)
        return float((ac * bc).sum() / (ac.pow(2).sum().sqrt() * bc.pow(2).sum().sqrt() + 1e-12))

    def best_agree(a, b, sel):
        return float((a[sel].argmin(1) == b[sel].argmin(1)).float().mean())

    def sign_agree(a, b, sel):
        return float(((a[sel] > 0) == (b[sel] > 0)).float().mean())
    for sel_name, sel in (("all_requests", mcount >= 0), ("with_memory_cells", mcount > 0), ("without", mcount == 0)):
        o = {}
        for g in ("all", "memory"):
            for nm in ("gumbel", "clara", "codex"):
                e = est[f"{nm}_{g}"]
                o[f"{nm}_{g}"] = {"within_corr": within_corr(e, fin_rep[g], sel), "best_agree": best_agree(e, fin_rep[g], sel),
                                  "sign_agree": sign_agree(e, fin_rep[g], sel)}
        o["finite_mean_by_candidate"] = {g: dict(zip(CAND, fin_rep[g][sel].mean(0).tolist())) for g in ("all", "memory")}
        for nm in ("gumbel", "clara", "codex"):
            o[f"{nm}_mean_by_candidate"] = {g: dict(zip(CAND, est[f"{nm}_{g}"][sel].mean(0).tolist())) for g in ("all", "memory")}
        out[sel_name] = o
    # inclusion curves: finite L(m) - L(0) against m * dL/dM(0), per candidate, all cells
    curves = {}
    for i, c in enumerate(CAND):
        fin_m = {m: cat(lambda r: sum(r[s]["ramp"] * (r[s]["finite"][f"include_{i}_{m}"][:, 0] - r[s]["finite"]["ref"][:, 0]) for s in LEVELS)) for m in MASKS}
        lin = cat(lambda r: sum(r[s]["ramp"] * r[s]["est"]["dM_incl_all"][:, i] for s in LEVELS))
        curves[c] = {"finite_by_mask": {str(m): float(v.mean()) for m, v in fin_m.items()}, "linear_at_full": float(lin.mean()),
                     "sign_agree_full": float(((fin_m[1.0] > 0) == (lin > 0)).float().mean()),
                     "corr_full": float(torch.corrcoef(torch.stack([fin_m[1.0], lin]))[0, 1])}
    out["inclusion_curves_all_cells"] = curves
    # by level: the finite replacement effect of each candidate, all cells
    out["finite_replace_by_level"] = {str(s): dict(zip(CAND, cat(lambda r: torch.stack([r[s]["finite"][f"replace_{i}"][:, 0] - r[s]["finite"]["ref"][:, 0] for i in range(NC)], -1)).mean(0).tolist())) for s in LEVELS}
    out["gumbel_estimate_by_level"] = {str(s): dict(zip(CAND, cat(lambda r: r[s]["est"]["gumbel_all"]).mean(0).tolist())) for s in LEVELS}
    (RUN / f"{OUTN}.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "summarise":
        summarise(torch.load(RUN / f"{OUTN}.pt", weights_only=False))
    else:
        main()
