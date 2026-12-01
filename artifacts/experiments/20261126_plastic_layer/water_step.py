"""Why the write at one drink doesn't move the next drink's prediction (RESULTS.md section 5), run 11-27 at the user's
go-ahead ("read and run what you need").

The 76 water +2 events that come 1-3 frames after the previous drink, the trained layer at update 2000, the same
episodes, rules and write pass as evaluate.py. For each pair (earlier drink t0, next drink t1), at the counter's cell:

1. **The inner step's own effect** (TTT's diagnostic, Sun et al. 2024: the inner loss on a token before and after its
   own step). The error at t0 with the state before t0's write, and with that state plus k times t0's write, k = 1, 4,
   16. The same hidden state and noise: only the fast state differs.
2. **The key match.** The cosine, per head, between the counter cell's query at t0 and at t1. As a baseline, the
   cosine between t0 and a frame with no drink 5-12 frames before t0, so a match is judged against what any
   frame's counter cell gives.
3. **Transfer, isolated.** The error at t1 with S_0 + k times t0's write alone (no decay, no other writes), k = 1, 4,
   16; and the share of 8 draws giving +2 with it at k = 1 and 16, paired with the slow world's draws.
4. **The direction.** The cosine between what the write adds to the counter cell's hidden state and the descent
   direction of that cell's error, at t0 (its own frame) and at t1 (the next drink).

Output: run/water_step.json; with STEP_KIND=food, run/food_step.json (the same readings at eat pairs with any gap:
the write is isolated, so forgetting plays no part; the separating control for whether content transfers where the
frozen world has a shared direction for the quantity, food's 0.20 against water's 0.03). With STEP_ALPHA1=1 (11-27, the
capacity question from ATLAS Proposition 1: a matrix memory holds at most O(d_k) independent keys, and every frame
writes 81 cells into 32-dimensional keys), the trajectory is rerun with forgetting off, and the next event also reads
the real accumulated state: the isolated write plus every write since the episode began.

    MAMBA_DETERMINISTIC=1 JAX_PLATFORMS=cpu PYTHONPATH=$PWD .venv/bin/python -m \
        artifacts.experiments.20261126_plastic_layer.water_step
"""
import os
os.environ.setdefault("JAX_PLATFORMS", "cpu")
import importlib, json, time

import numpy as np
import torch
import torch.nn.functional as F

E = importlib.import_module("artifacts.experiments.20261126_plastic_layer.evaluate")
EG, PLS, TRN, AI, C5, S2, S, FC, TR = E.EG, E.PLS, E.TRN, E.AI, E.C5, E.S2, E.S, E.FC, E.TR
DEV, P, RUN = E.DEV, E.P, E.RUN
KS = (1, 4, 16)
KIND = os.environ.get("STEP_KIND", "drink")     # "food": the same readings at eat pairs, any gap (the write is isolated)
GAP = (1, 3) if KIND == "drink" else (1, 10 ** 9)
CELL = EG.DRINK_CELL if KIND == "drink" else 64  # evaluate.py's counter cells
IDX = EG.DRINK if KIND == "drink" else EG.FOOD
NAME = "water_step" if KIND == "drink" else "food_step"
ALPHA1 = os.environ.get("STEP_ALPHA1") == "1"   # forgetting off along the real trajectory (every frame's writes kept)
if ALPHA1:
    NAME += "_alpha1"


def frames_of_interest(ts):
    """Pairs (t0, t1) with t1 - t0 in GAP, and a no-drink baseline frame for each t0."""
    pairs, base = [], {}
    for a, b in zip(ts[:-1], ts[1:]):
        if GAP[0] <= b - a <= GAP[1]:
            pairs.append((a, b))
            cands = [t for t in range(a - 12, a - 4) if t >= P and all(abs(t - s) > 1 for s in ts)]
            if cands:
                base[a] = cands[-1]
    return pairs, base


def capture(model, cfg, pl, st, e, keep, T_last, base_seed):
    """evaluate.write_pass's loop, keeping at frames `keep`: the hidden state, conditioning, target, ramp weight,
    the state before the frame's write, and the write itself (the term added to alpha S)."""
    den = model.denoiser
    head = type(den).head.__get__(den)
    S = pl.S0.detach().clone()[None].float()
    out = {}
    ts_all = list(range(P, T_last + 1))
    for a in range(0, len(ts_all), E.BATCH):
        ts = ts_all[a:a + E.BATCH]
        H, Cc, Bf, X0, Wr = E.windows(den, cfg, st, e, ts, base_seed + a)
        for i, t in enumerate(ts):
            h = H[i:i + 1][:, None]
            cc = tuple(z[i:i + 1] for z in Cc)
            with torch.autocast(device_type="cuda", enabled=False):
                q = pl.query(h[:, 0, :PLS.N_PERIPHERY])
            with torch.enable_grad():
                with torch.autocast(device_type="cuda", enabled=False):
                    r = torch.einsum("bhkv,bchk->bchv", S, q).detach().requires_grad_(True)
                    res = pl.out(r.flatten(-2))
                with TR.autocast(DEV, cfg):
                    o = head(torch.cat([h[:, :, :PLS.N_PERIPHERY] + res[:, None].to(h.dtype), h[:, :, PLS.N_PERIPHERY:]], 2), cc)
                l_cell = Wr[i] * (o[0][0, 0].float() - X0[i].float()) ** 2
                ev, = torch.autograd.grad(l_cell.sum(), r)
            with torch.no_grad(), torch.autocast(device_type="cuda", enabled=False):
                eta, alpha = pl.gates(h[:, 0, :PLS.N_PERIPHERY], Bf[i:i + 1])
                w = -torch.einsum("bch,bchk,bchv->bhkv", eta, q, ev / pl.err_rms)
                if t in keep:
                    out[t] = {"h": h.detach().clone(), "cc": tuple(z.clone() for z in cc), "x0": X0[i].clone(), "wr": Wr[i].clone(),
                              "S": S.clone(), "w": w.clone(), "q": q[0, CELL].clone()}
                S = (1.0 if ALPHA1 else alpha[..., None, None]) * S + w
    return out


def cell_eval(den, pl, cfg, f, S, grad=False):
    """The counter cell's error at a kept frame with fast state S, and (grad) the gradient of that error with respect
    to the cell's hidden state and the residual S adds there."""
    head = type(den).head.__get__(den)
    h = f["h"].float().clone()
    with torch.enable_grad():
        hc = h[0, 0, CELL].clone().requires_grad_(grad)
        with torch.autocast(device_type="cuda", enabled=False):
            q = pl.query(h[:, 0, :PLS.N_PERIPHERY])
            res = pl.out(torch.einsum("bhkv,bchk->bchv", S, q).flatten(-2))[0]       # [81, W]
        hp = h[0, 0, :PLS.N_PERIPHERY] + res
        hp = torch.cat([hp[:CELL], (hc + res[CELL])[None], hp[CELL + 1:]], 0)
        hh = torch.cat([hp[None, None], h[:, :, PLS.N_PERIPHERY:]], 2).to(f["h"].dtype)
        with TR.autocast(DEV, cfg):
            o = head(hh, f["cc"])
        err = (f["wr"] * (o[0][0, 0, CELL].float() - f["x0"][CELL].float()) ** 2).sum()
        g = torch.autograd.grad(err, hc)[0] if grad else None
    return float(err), g, res[CELL].detach()


def main(n_eps=20):
    model, cfg = AI.load(C5.CK); model.requires_grad_(False).eval()
    E.EV._MEM["model"] = model
    R = S2.load_readers(model, cfg)
    den = model.denoiser
    pl = PLS.Plastic(den.W, TRN.LAYER["heads"], TRN.LAYER["dk"], TRN.LAYER["dv"]).to(DEV)
    pl.load_state_dict(torch.load(RUN / "plastic_2000.pt", map_location=DEV, weights_only=False)["plastic"]); pl.eval()
    for q in pl.parameters():
        q.requires_grad_(False)
    PLS.install(den, pl)
    L = dict(np.load(S.LABELS / "s0_dev_labels.npz"))
    so = np.r_[0, np.cumsum(L["ep_T"] + 1)]
    dl = S.episodes(L)
    S0 = pl.S0.detach()[None].float()
    rows, t_start, done = [], time.time(), 0
    for e in EG.episodes_for(KIND, L, dl, so):
        if done >= n_eps:
            break
        ep = dl[e]
        frames, drink, food, rew, term, acts = EG.replayed(KIND, ep)
        cnt = drink if KIND == "drink" else food
        ts = EG.events_of(KIND, drink, food)
        if len(ts) < 2:
            continue
        done += 1
        pairs, base = frames_of_interest(ts)
        if not pairs:
            continue
        st = FC.episode_state(model, cfg, frames, rew, term, acts, e)
        keep = {t for p in pairs for t in p} | set(base.values())
        # the same seed as evaluate.py's rule-B write pass, so the trajectory is the evaluated one
        fr = capture(model, cfg, pl, st, e, keep, max(ts), 9_100_003 * (e + 1) + 1)
        for t0, t1 in pairs:
            a, b = fr[t0], fr[t1]
            prev = int(cnt[t1 - 1])
            row = {"e": e, "t0": t0, "t1": t1, "gap": t1 - t0, "earlier": ts.index(t1), "inc": int(cnt[t1] - cnt[t1 - 1])}
            # 1. own frame
            e0, g0, _ = cell_eval(den, pl, cfg, a, a["S"], grad=True)
            row["self"] = {"before": e0}
            for k in KS:
                row["self"][f"x{k}"] = cell_eval(den, pl, cfg, a, a["S"] + k * a["w"])[0]
            r_self = cell_eval(den, pl, cfg, a, a["S"] + a["w"])[2] - cell_eval(den, pl, cfg, a, a["S"])[2]
            row["self_direction"] = float(F.cosine_similarity(r_self, -g0, dim=0))
            # 2. keys
            row["key_cos"] = (a["q"] * b["q"]).sum(-1).tolist()
            if t0 in base:
                row["key_cos_baseline"] = (a["q"] * fr[base[t0]]["q"]).sum(-1).tolist()
            # 3. isolated transfer
            e1_traj, g1, _ = cell_eval(den, pl, cfg, b, b["S"], grad=True)
            row["next"] = {"trajectory": e1_traj, "S0": cell_eval(den, pl, cfg, b, S0)[0]}
            for k in KS:
                row["next"][f"x{k}"] = cell_eval(den, pl, cfg, b, S0 + k * a["w"])[0]
            r_next = cell_eval(den, pl, cfg, b, S0 + a["w"])[2] - cell_eval(den, pl, cfg, b, S0)[2]
            row["next_direction"] = float(F.cosine_similarity(r_next, -g1, dim=0))
            row["residual_norm"] = {"self": float(r_self.norm()), "next": float(r_next.norm()), "h": float(a["h"][0, 0, CELL].float().norm())}
            if ALPHA1:
                # the real trajectory with forgetting off: t0's write plus every other write since the episode began
                acc = b["S"] - S0
                row["trajectory_alpha1"] = {f"x{k}": cell_eval(den, pl, cfg, b, S0 + k * acc)[0] for k in KS}
                r_tr = cell_eval(den, pl, cfg, b, S0 + acc)[2] - cell_eval(den, pl, cfg, b, S0)[2]
                row["trajectory_alpha1_direction"] = float(F.cosine_similarity(r_tr, -g1, dim=0))
                row["trajectory_alpha1_norms"] = {"accumulated": float(acc.norm()), "t0_write": float(a["w"].norm()), "residual": float(r_tr.norm())}
            # draws: the slow world, and S_0 + k * write
            row["draws"] = {"slow": E.draws(model, cfg, R, st, e, t1, IDX, prev)}
            for k in (1, 16):
                row["draws"][f"x{k}"] = E.draws(model, cfg, R, st, e, t1, IDX, prev, S0 + k * a["w"])
            if ALPHA1:
                row["draws"]["trajectory_alpha1_x16"] = E.draws(model, cfg, R, st, e, t1, IDX, prev, S0 + 16 * (b["S"] - S0))
            rows.append(row)
        del st, fr
        torch.cuda.empty_cache()
        print(e, done, len(rows), f"{time.time() - t_start:.0f} s", flush=True)
    (RUN / f"{NAME}_rows.json").write_text(json.dumps(rows) + "\n")
    res = summarise(rows)
    (RUN / f"{NAME}.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


def summarise(rows):
    m = lambda xs: float(np.mean(xs))
    out = {"pairs": len(rows), "episodes": len({r["e"] for r in rows})}
    out["own_frame_error"] = {k: m([r["self"][k] for r in rows]) for k in rows[0]["self"]}
    out["own_frame_relative"] = {k: m([r["self"][k] / max(r["self"]["before"], 1e-6) - 1 for r in rows]) for k in rows[0]["self"] if k != "before"}
    out["own_frame_direction"] = m([r["self_direction"] for r in rows])
    kc = np.array([r["key_cos"] for r in rows]); kb = np.array([r["key_cos_baseline"] for r in rows if "key_cos_baseline" in r])
    out["key_cos_per_head"] = kc.mean(0).tolist(); out["key_cos_baseline_per_head"] = kb.mean(0).tolist() if len(kb) else None
    out["next_error"] = {k: m([r["next"][k] for r in rows]) for k in rows[0]["next"]}
    out["next_relative_to_S0"] = {k: m([r["next"][k] / max(r["next"]["S0"], 1e-6) - 1 for r in rows]) for k in rows[0]["next"] if k.startswith("x")}
    out["next_direction"] = m([r["next_direction"] for r in rows])
    out["residual_norm"] = {k: m([r["residual_norm"][k] for r in rows]) for k in rows[0]["residual_norm"]}
    out["changed_drawn"] = {k: m([np.mean(np.array(r["draws"][k]) == r.get("inc", 2)) for r in rows]) for k in rows[0]["draws"]}
    out["own_frame_total_change"] = {k: sum(r["self"][k] for r in rows) / sum(r["self"]["before"] for r in rows) - 1 for k in rows[0]["self"] if k != "before"}
    out["next_total_change_vs_S0"] = {k: sum(r["next"][k] for r in rows) / sum(r["next"]["S0"] for r in rows) - 1 for k in rows[0]["next"] if k.startswith("x")}
    if "trajectory_alpha1" in rows[0]:
        out["trajectory_alpha1_total_change_vs_S0"] = {k: sum(r["trajectory_alpha1"][k] for r in rows) / sum(r["next"]["S0"] for r in rows) - 1 for k in rows[0]["trajectory_alpha1"]}
        out["trajectory_alpha1_direction"] = m([r["trajectory_alpha1_direction"] for r in rows])
        out["trajectory_alpha1_norms"] = {k: m([r["trajectory_alpha1_norms"][k] for r in rows]) for k in rows[0]["trajectory_alpha1_norms"]}
    out["draws_differ_from_slow"] = {k: m([np.mean(np.array(r["draws"][k]) != np.array(r["draws"]["slow"])) for r in rows]) for k in rows[0]["draws"] if k != "slow"}
    return out


if __name__ == "__main__":
    main()
