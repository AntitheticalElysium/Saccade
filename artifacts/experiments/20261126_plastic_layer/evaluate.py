"""The premise test's readings (PLAN.md step 3). The trained layer is run with no further training on the rule-change
episodes, against the same episodes under the stored rules.

The episodes are event_gradients.py's: 20 per event, drink and food. Each is replayed under rule B (water +2, or food
+1 extra) and under rule A (the game).

1. **The write pass.** The layer writes on every real frame of the episode (P1.5's frames, in order), with the world's
   own loss on each.
   - It is EV.frame_losses' life form, one noise draw per frame: the target at a uniform signal level on the shortcut
     grid at the finest step, and the context at the sampler's context signal.
   - Per cell, it reads the world's error with the layer's read and without it, the gates, and the fast state before
     each event.
2. **The draws.** At every event, 8 draws through the K-step sampler (C4.samples), with the fast state written before
   it, against the same 8 draws without the layer (the slow world). The counter's increment is read from each draw.

Output: evaluation_<update>.json and the per-event units.

    MAMBA_DETERMINISTIC=1 JAX_PLATFORMS=cpu PYTHONPATH=$PWD .venv/bin/python -m \
        artifacts.experiments.20261126_plastic_layer.evaluate [update] [episodes]
"""
import os
os.environ.setdefault("JAX_PLATFORMS", "cpu")
import importlib, json, sys, time
from pathlib import Path

import numpy as np
import torch

EG = importlib.import_module("artifacts.experiments.20261126_surprise_evidence.event_gradients")
PLS = importlib.import_module("artifacts.experiments.20261126_plastic_layer.plastic")
TRN = importlib.import_module("artifacts.experiments.20261126_plastic_layer.train")
EV, FC, AI, C4, C5, S2, S, M, TR = EG.EV, EG.FC, EG.AI, EG.C4, EG.C5, EG.S2, EG.S, EG.EV.M, EG.EV.TR
DEV, P = EG.DEV, EG.P
HERE = Path(__file__).resolve().parent
RUN = TRN.RUN
BATCH = 48


def windows(den, cfg, st, e, ts, seed):
    """EV.frame_losses' inputs with one noise draw. The patched head keeps each window's last frame
    -> (h [W, n, Wd], c, belief [W, Wd], x0 periphery [W, 81, C], ramp weight [W])."""
    c, Pe, rin, bp = st
    sc = cfg["edm"]["shortcut"]; k = sc["k_max"]
    Wn = len(ts)
    stack = lambda a: torch.stack([a[0, t - P:t + 1] for t in ts])
    x0 = [stack(a) for a in Pe.parts()]
    g = torch.Generator(device=DEV).manual_seed(seed)
    noise = [torch.randn(x.shape, device=DEV, generator=g) for x in x0]
    s = torch.randint(0, k, (Wn,), device=DEV, generator=g)
    tau = s.float() / k
    tc = sc["context_signal"] / k
    xin = [(1 - tc) * n + tc * x for x, n in zip(x0, noise)]
    xin[0][:, -1] = (1 - tau[:, None, None]) * noise[0][:, -1] + tau[:, None, None] * x0[0][:, -1]
    xin[2][:, -1] = (1 - tau[:, None]) * noise[2][:, -1] + tau[:, None] * x0[2][:, -1]
    xin[1][:, -1] = 0
    sg = torch.full((Wn, P + 1), sc["context_signal"], device=DEV, dtype=torch.long); sg[:, -1] = s
    em = torch.full((Wn, P + 1), k.bit_length() - 1, device=DEV, dtype=torch.long)
    code = M.shortcut_code(sg, em, k)
    den._pl["mode"] = "capture"
    with torch.no_grad(), TR.autocast(DEV, cfg):
        den(tuple(xin), (code, code), stack(c["prev_action"]), EV.st_memory(st, ts), stack(Pe.fix), stack(c["episode"]), stack(c["valid"]))
    ctx = den._pl
    den._pl["mode"] = "off"
    return ctx["h"], ctx["c"], ctx["b"], x0[0][:, -1], sc["ramp"][0] * tau + sc["ramp"][1]


def write_pass(model, cfg, pl, st, e, T_last, base_seed):
    """The layer's writes over frames P..T_last -> the fast state before every frame, per-cell errors with and without
    the read, and the gates."""
    den = model.denoiser
    head = type(den).head.__get__(den)
    S = pl.S0.detach().clone()[None].float()
    before, err_w, err_o, eta_c, alpha_f = {}, [], [], [], []
    ts_all = list(range(P, T_last + 1))
    for a in range(0, len(ts_all), BATCH):
        ts = ts_all[a:a + BATCH]
        H, Cc, Bf, X0, Wr = windows(den, cfg, st, e, ts, base_seed + a)
        for i, t in enumerate(ts):
            before[t] = S.clone()
            h = H[i:i + 1][:, None]                                      # [1, 1, n, Wd]
            cc = tuple(z[i:i + 1] for z in Cc)
            with torch.autocast(device_type="cuda", enabled=False):
                q = pl.query(h[:, 0, :PLS.N_PERIPHERY])
            with torch.enable_grad():
                with torch.autocast(device_type="cuda", enabled=False):
                    r = torch.einsum("bhkv,bchk->bchv", S, q).detach().requires_grad_(True)
                    res = pl.out(r.flatten(-2))
                with TR.autocast(DEV, cfg):
                    o = head(torch.cat([h[:, :, :PLS.N_PERIPHERY] + res[:, None].to(h.dtype), h[:, :, PLS.N_PERIPHERY:]], 2), cc)
                l_cell = Wr[i] * (o[0][0, 0].float() - X0[i].float()) ** 2   # [81, C]
                ev, = torch.autograd.grad(l_cell.sum(), r)
            with torch.no_grad():
                with TR.autocast(DEV, cfg):
                    o0 = head(h, cc)
                err_w.append(l_cell.detach().sum(-1).cpu().numpy())
                err_o.append((Wr[i] * (o0[0][0, 0].float() - X0[i].float()) ** 2).sum(-1).cpu().numpy())
                with torch.autocast(device_type="cuda", enabled=False):
                    eta, alpha = pl.gates(h[:, 0, :PLS.N_PERIPHERY], Bf[i:i + 1])
                    S = pl.write(S, q, ev / pl.err_rms, eta, alpha)
                eta_c.append(eta[0].mean(-1).cpu().numpy()); alpha_f.append(float(alpha.mean()))
    return before, np.array(err_w), np.array(err_o), np.array(eta_c), np.array(alpha_f), ts_all


def draws(model, cfg, R, st, e, t, idx, prev, S=None):
    den = model.denoiser
    if S is None:
        den._pl["mode"] = "off"
    else:
        den._pl.update(mode="fixed", S=S)
    out = [int(EG.digit(R, *C4.samples(model, cfg, st, e, [t], k), idx)[0]) - prev for k in range(FC.DRAWS)]
    den._pl["mode"] = "off"
    return out


def main(update=2000, n_eps=20):
    model, cfg = AI.load(C5.CK); model.requires_grad_(False).eval()
    EV._MEM["model"] = model
    R = S2.load_readers(model, cfg)
    den = model.denoiser
    pl = PLS.Plastic(den.W, TRN.LAYER["heads"], TRN.LAYER["dk"], TRN.LAYER["dv"]).to(DEV)
    sd = torch.load(RUN / f"plastic_{update}.pt", map_location=DEV, weights_only=False)
    pl.load_state_dict(sd["plastic"]); pl.eval()
    for q in pl.parameters():
        q.requires_grad_(False)
    PLS.install(den, pl)
    L = dict(np.load(S.LABELS / "s0_dev_labels.npz"))
    so = np.r_[0, np.cumsum(L["ep_T"] + 1)]
    dl = S.episodes(L)
    units, t0 = [], time.time()
    cells = {"drink": EG.DRINK_CELL, "food": 64}
    for kind in ("drink", "food"):
        idx = EG.DRINK if kind == "drink" else EG.FOOD
        done = 0
        for e in EG.episodes_for(kind, L, dl, so):
            if done >= n_eps:
                break
            ep = dl[e]
            fr_b = EG.replayed(kind, ep)
            ts_b = EG.events_of(kind, fr_b[1], fr_b[2])
            if len(ts_b) < 2:
                continue
            done += 1
            for rule in ("B", "A"):
                frames, drink, food, rew, term, acts = fr_b if rule == "B" else EG.replay(ep.shard, ep.slot)
                cnt = drink if kind == "drink" else food
                ts = EG.events_of(kind, drink, food)
                if not ts:
                    continue
                st = FC.episode_state(model, cfg, frames, rew, term, acts, e)
                before, ew, eo, eta, alpha, ts_all = write_pass(model, cfg, pl, st, e, max(ts), 9_100_003 * (e + 1) + (rule == "B"))
                pos = {t: i for i, t in enumerate(ts_all)}
                c_ = cells[kind]
                ev_rows = [pos[t] for t in ts]
                other = np.ones(len(ts_all), bool); other[ev_rows] = False
                rec = {"kind": kind, "rule": rule, "e": e, "frames": len(ts_all),
                       "map_error_with": float(ew[:, :63].mean()), "map_error_without": float(eo[:, :63].mean()),
                       "hud_error_with": float(ew[:, 63:].mean()), "hud_error_without": float(eo[:, 63:].mean()),
                       "eta_event_cell_at_events": float(eta[ev_rows, c_].mean()), "eta_other_cells_at_events": float(np.delete(eta[ev_rows], c_, 1).mean()),
                       "eta_event_cell_elsewhere": float(eta[other, c_].mean()) if other.any() else None,
                       "alpha_at_events": float(alpha[ev_rows].mean()), "alpha_elsewhere": float(alpha[other].mean()) if other.any() else None,
                       "events": []}
                for k_, t in enumerate(ts):
                    prev = int(cnt[t - 1]); inc = int(cnt[t] - cnt[t - 1])
                    rec["events"].append({"t": t, "earlier": k_, "prev": prev, "inc": inc,
                                          "event_error_with": float(ew[pos[t], c_]), "event_error_without": float(eo[pos[t], c_]),
                                          "drawn_with": draws(model, cfg, R, st, e, t, idx, prev, before[t]),
                                          "drawn_without": draws(model, cfg, R, st, e, t, idx, prev)})
                units.append(rec)
                del st
                torch.cuda.empty_cache()
            print(kind, e, done, f"{time.time() - t0:.0f} s", flush=True)
    (RUN / f"evaluation_{update}_units.json").write_text(json.dumps(units) + "\n")
    res = summarise(units)
    (RUN / f"evaluation_{update}.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


def summarise(units):
    out = {}
    for kind in ("drink", "food"):
        for rule in ("A", "B"):
            u = [x for x in units if x["kind"] == kind and x["rule"] == rule]
            if not u:
                continue
            o = {"episodes": len(u)}
            for band, sel in (("0", lambda k: k == 0), ("1", lambda k: k == 1), ("2+", lambda k: k >= 2)):
                ev = [v for x in u for v in x["events"] if sel(v["earlier"])]
                if not ev:
                    continue
                # rule B: the true (changed) increment; rule A: the true increment and the changed one (a false positive)
                ch = (lambda v: v["inc"]) if rule == "B" else (lambda v: v["inc"] + 1)
                o[band] = {"events": len(ev),
                           "true_drawn_with": float(np.mean([np.mean(np.array(v["drawn_with"]) == v["inc"]) for v in ev])),
                           "true_drawn_without": float(np.mean([np.mean(np.array(v["drawn_without"]) == v["inc"]) for v in ev])),
                           "event_error_with": float(np.mean([v["event_error_with"] for v in ev])),
                           "event_error_without": float(np.mean([v["event_error_without"] for v in ev]))}
                if rule == "A":
                    o[band]["changed_rule_drawn_with"] = float(np.mean([np.mean(np.array(v["drawn_with"]) == ch(v)) for v in ev]))
                    o[band]["changed_rule_drawn_without"] = float(np.mean([np.mean(np.array(v["drawn_without"]) == ch(v)) for v in ev]))
            fw = np.array([x["frames"] for x in u], float)
            for key in ("map_error", "hud_error"):
                a = np.array([x[f"{key}_with"] for x in u]); b = np.array([x[f"{key}_without"] for x in u])
                o[key] = {"with": float((a * fw).sum() / fw.sum()), "without": float((b * fw).sum() / fw.sum()),
                          "relative": float(((a - b) * fw).sum() / (b * fw).sum())}
            for key in ("eta_event_cell_at_events", "eta_other_cells_at_events", "eta_event_cell_elsewhere", "alpha_at_events", "alpha_elsewhere"):
                vals = [x[key] for x in u if x[key] is not None]
                o[key] = float(np.mean(vals)) if vals else None
            out[f"{kind}_{rule}"] = o
    return out


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 2000, int(sys.argv[2]) if len(sys.argv) > 2 else 20)
