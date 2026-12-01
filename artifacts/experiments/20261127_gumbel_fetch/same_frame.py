"""SAME-FRAME set dependence (Codex's design, 11-27): the same candidate frame, the same swap and noise, only the
background changes. Sets (pool: E1..E4 the starting rule's top 4, F1..F3 the three newest frames not in E, x a random
frame not in E or F, E5):
- fresh frame F1's value: {E1,E2,E3,F1} - {E1,E2,E3,E4} (no fresh background) against {E1,E2,F2,F1} - {E1,E2,F2,E4}
  (fresh F2 in the background);
- entering frame E4's value against a neutral x: {E1,E2,E3,E4} - {E1,E2,E3,x} (entering background) against
  {F1,F2,F3,E4} - {F1,F2,F3,x} (fresh background).
Output run/same_frame.json / .pt. (The rest of this docstring is set_audit's, which this file was derived from.)

Do recent and entering frames complement each other, and does the read's attention explain the mask derivative's
overstatement? (11-27, after credit_audit.py: from the starting rule's set, the best single change is the read's own
recent favourite; from three recent frames, an entering one.)

**1. Complementarity.** On the same requests, noise and levels as credit_audit, the finite loss of sets of 4 from:
- E1..E4, the starting rule's top 4 (entering share, newest first on ties);
- S1..S4, the read's own score's top 4 (its recency choice), taken from frames not already in E.

The sets are E4, S1+E1..E3, S1S2+E1E2, S1S2S3+E1, and S4.
- **The claim:** an interior mix beats both ends. Each frame's marginal value then depends on the set, which a score
  rating frames one at a time can't represent.
- **The competing explanation:** one end is best, and the drift is a credit artifact only.

**2. The overstatement's mechanism.** A frame added at mask m takes the attention share m a / (m a + b) of a cell.
- Its derivative at 0 is a/b, its full effect a/(a + b) = p, so the derivative overstates by 1/(1 − p).
- The script adds S1 (whichever S isn't in E), E5 and a random frame to E4 at m = 1, with the read's attention captured
  (world.py's explicit path, `den.capture`).
- It reports, per candidate, the attention share p on the drawn world cells where the frame holds the place, and the
  implied factor. credit_audit's observed factors, by the loss: shared best 13×, view best 22×, the starting rule's
  fifth 11×, random 4–6×.

Output run/set_audit.json and run/set_audit.pt.

    MAMBA_DETERMINISTIC=1 LOC_DEVICE=cuda JAX_PLATFORMS=cpu PYTHONPATH=$PWD .venv/bin/python -m \
        artifacts.experiments.20261127_gumbel_fetch.set_audit
"""
import importlib, json, os, sys, time
from pathlib import Path

import numpy as np
import torch

CA = importlib.import_module("artifacts.experiments.20261127_gumbel_fetch.credit_audit")
W, FR, PL, PR, S2, D, M, TR = CA.W, CA.FR, CA.PL, CA.PR, CA.S2, CA.D, CA.M, CA.TR
DEV, SB, MAP = CA.DEV, CA.SB, CA.MAP
RUN = CA.RUN
CHUNKS, WARM = int(os.environ.get("SA_CHUNKS", 9)), int(os.environ.get("SA_WARM", 4))
LEVELS = CA.LEVELS
FIELDS = CA.FIELDS
SUBSET = CA.SUBSET
GROUP = CA.GROUP
# pool slots: 0-3 E1..E4, 4 E5, 5-7 F1..F3 (newest not in E), 8 x (random, not in E or F), 9 unused (x again)
SETS = {"E123+E4": [0, 1, 2, 3], "E123+F1": [0, 1, 2, 5], "E12F2+F1": [0, 1, 6, 5], "E12F2+E4": [0, 1, 6, 3],
        "E123+x": [0, 1, 2, 8], "F123+E4": [5, 6, 7, 3], "F123+x": [5, 6, 7, 8]}
PROBE = {}


def set_fetch(mem, gen):
    @torch.no_grad()
    def fetch(score, b, t, xq, belief, k, explore=0, g=None, unc_now=None):
        Fm = max(int(t.max()), 1)
        f, ok, mc = mem.facts(b, t, xq, Fm, unc_now, memcell=True)
        Q, Wd = len(b), max(Fm, 10)
        ninf = -float("inf")
        okf = torch.zeros(Q, Wd, dtype=torch.bool, device=DEV); okf[:, :Fm] = ok
        def ranked(v, taken):                                            # newest first on ties
            vv = torch.full((Q, Wd), ninf, device=DEV); vv[:, :Fm] = v
            vv = vv.masked_fill(~okf | taken, ninf)
            sv, si = vv.flip(-1).sort(dim=-1, descending=True, stable=True)
            return Wd - 1 - si, torch.isfinite(sv)
        taken = torch.zeros(Q, Wd, dtype=torch.bool, device=DEV)
        ei, eo = ranked(f[..., 0].float(), taken)
        E, Eok = ei[:, :5], eo[:, :5]
        taken.scatter_(1, E, Eok)
        idx = torch.arange(Fm, device=DEV, dtype=torch.float)[None].expand(Q, -1)
        fi_, fo_ = ranked(idx, taken)                                    # newest first, outside E
        Fr, Fok = fi_[:, :3], fo_[:, :3]
        taken.scatter_(1, Fr, Fok | taken.gather(1, Fr))
        r = torch.rand(Q, Wd, device=DEV, generator=gen).masked_fill(~okf | taken, ninf)
        Rj = r.argmax(1, keepdim=True); Rok = torch.isfinite(torch.gather(r, 1, Rj))
        frames = torch.cat([E, Fr, Rj, Rj], 1); fok = torch.cat([Eok, Fok, Rok, Rok], 1)
        frames = torch.where(fok, frames, torch.zeros_like(frames)).clamp(max=Fm - 1)
        facts = torch.gather(f, 1, frames[..., None].expand(-1, -1, FR.NF)) * fok[..., None]
        c, fth, kok = mem.content(b, frames, fok)
        return {"content": c.half(), "fth": fth.float(), "facts": facts.float(), "kok": kok, "xq": xq.float(),
                "belief": belief.half(), "frames": frames, "fok": fok, "memcell": mc}
    return fetch


def main():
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
    sc = cfg["edm"]["shortcut"]
    k = sc["k_max"]; step = k.bit_length() - 1
    split = D.load_split(cfg)
    streams = PR.PosStreams(split["train"], d["streams"], P, seed=ck["world_seed"], targets_offsets=D.frame_offsets(split["train"]))
    streams.load_state(ck["streams"])
    spos, start = PR.label_positions(split["train"])
    carry, cache, record = ck["carry"], ck["cache"].to(DEV), ck["record"].to(DEV)
    sb = FR.ChunkMemory(parts, d["streams"], split["train"], spos, start, Bd)
    sb.K = 10
    sb.cache = FR.empty_pin((d["streams"], 16), 10, rel["nW"], Bd)
    sb.mem.fetch = set_fetch(sb.mem, torch.Generator(device=DEV).manual_seed(20261127))
    ramp = {s: sc["ramp"][0] * s / k + sc["ramp"][1] for s in LEVELS}
    rows_out = []
    noise_gen = torch.Generator(device=DEV)
    AUD = {}
    t0 = time.time()

    def forward(xw, noise, s, pin, reps, aux):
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
        return ((out[0][:, -1].float() - rep(xw[0][:, -1].float())) ** 2).sum(-1)

    def stack_pins(pins):
        return {key: torch.cat([p[key] for p in pins]) for key in pins[0]}

    def audit_subset(choices, pin, mot_all, x0, prev_action, memory, fix, episode, valid):
        b_, t_ = (torch.tensor(z, device=DEV) for z in zip(*choices))
        win = t_[:, None] + torch.arange(-P, 1, device=DEV)
        get = lambda a: a[b_[:, None], win]
        xw = [get(z) for z in x0]
        mem_ = tuple(get(z) for z in memory) if isinstance(memory, tuple) else get(memory)
        aux = (get(prev_action), mem_, get(fix), get(episode), get(valid), get(mot_all))
        q = {key: get(v) for key, v in pin.items()}
        q["content"] = q["content"].float()
        mc = q["memcell"][:, -1]
        n = len(b_)
        res = {"memory_cells": mc.sum(-1).cpu(), "facts": q["facts"][:, -1].cpu(), "frames": q["frames"][:, -1].cpu(), "t": t_.cpu()}
        for s in LEVELS:
            noise_gen.manual_seed(int(1_000_003 * AUD["u"] + 1009 * AUD["mi"] + s))
            noise = [torch.randn(z.shape, device=DEV, generator=noise_gen) for z in xw]
            errs = {}
            with torch.no_grad():
                vs = [(nm, CA.window_pin(q, sl, 4)) for nm, sl in SETS.items()]
                per = max(1, GROUP // max(n, 1))
                for a in range(0, len(vs), per):
                    grp = vs[a:a + per]
                    e = forward(xw, noise, s, stack_pins([p for _, p in grp]), len(grp), aux)
                    for j, (nm, _) in enumerate(grp):
                        ej = e[j * n:(j + 1) * n]
                        errs[nm] = torch.stack([ej.sum(-1), (ej[:, cells] * mc).sum(-1)], -1).cpu()
                # the probes: E4 plus one frame at m = 1, the read's attention captured (explicit path)
                att = {}
                for nm, slot in PROBE.items():
                    den.capture = {}
                    e = forward(xw, noise, s, CA.window_pin(q, [0, 1, 2, 3, slot], 5), 1, aux)
                    fw = den.capture["frame_weight"][:, -1].float()      # [n, MAP, 5] heads averaged, the target frame
                    den.capture = None
                    show = q["kok"][:, -1, slot].cpu()                    # [n, nW] world cells the probe frame holds
                    p_ = fw[:, cells.cpu(), 4]                            # [n, nW] its share of each world cell's attention
                    att[nm] = {"p_where_shown": p_[show].mean().item() if show.any() else float("nan"),
                               "factor_where_shown": (1 / (1 - p_[show].clamp(max=0.999))).mean().item() if show.any() else float("nan"),
                               "p_memory_where_shown": p_[show & mc.cpu()].mean().item() if (show & mc.cpu()).any() else float("nan"),
                               "share_of_view_shown": show.float().mean().item(),
                               "loss_change": torch.stack([e.sum(-1), (e[:, cells] * mc).sum(-1)], -1).cpu() - errs["E4"]}
            res[s] = {"sets": errs, "probe": att, "ramp": ramp[s]}
        rows_out.append(res)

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
            pin, motion = sb.feats(chunk, Pc, bel, den.mem_score, gen, k=10, explore=0)
        del Pc, bel
        boot = TR.bootstrap_rows(cfg, ck["world_seed"], base_u + u)
        for mi, rows in enumerate(np.array_split(np.arange(d["streams"]), micro)):
            AUD.update(u=u, mi=mi, epids=chunk["ep_index"][rows])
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
        print("chunk", u, "requests", sum(len(r["memory_cells"]) for r in rows_out), f"{time.time() - t0:.0f} s", flush=True)
        torch.save(rows_out, RUN / "same_frame.pt")
    summarise(rows_out)


def summarise(rows):
    cat = lambda fn: torch.cat([fn(r) for r in rows])
    mcount = cat(lambda r: r["memory_cells"]).float().numpy()
    tot = {nm: cat(lambda r: sum(r[s]["ramp"] * r[s]["sets"][nm] for s in LEVELS)).numpy() for nm in SETS}   # [N, 2]
    rng = np.random.default_rng(0)
    out = {"requests": int(len(mcount)), "with_memory_cells": int((mcount > 0).sum()), "sets": SETS}
    contrasts = {"F1_value_no_fresh_background": ("E123+F1", "E123+E4"), "F1_value_fresh_background": ("E12F2+F1", "E12F2+E4"),
                 "E4_value_entering_background": ("E123+E4", "E123+x"), "E4_value_fresh_background": ("F123+E4", "F123+x")}
    for sel_name, sel in (("all_requests", mcount >= 0), ("with_memory_cells", mcount > 0)):
        o = {}
        for gi, g in ((0, "all"), (1, "memory")):
            base = tot["E123+E4"][sel, gi]
            idx = rng.integers(0, int(sel.sum()), size=(2000, int(sel.sum())))
            rel = lambda d: (float(d.sum() / base.sum()), [float(np.percentile([d[i].sum() / base[i].sum() for i in idx], q)) for q in (2.5, 97.5)])
            vals = {k: tot[a_][sel, gi] - tot[b_][sel, gi] for k, (a_, b_) in contrasts.items()}
            o[g] = {k: rel(v) for k, v in vals.items()}
            o[g]["F1_set_dependence(fresh_bg_minus_no_fresh_bg)"] = rel(vals["F1_value_fresh_background"] - vals["F1_value_no_fresh_background"])
            o[g]["E4_set_dependence(fresh_bg_minus_entering_bg)"] = rel(vals["E4_value_fresh_background"] - vals["E4_value_entering_background"])
        out[sel_name] = o
    (RUN / "same_frame.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "summarise":
        summarise(torch.load(RUN / "same_frame.pt", weights_only=False))
    else:
        main()
