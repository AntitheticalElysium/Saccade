"""Does the world's own evidence ramp up when a rule changes? (PLAN.md) A fast copy of P1.5's denoiser lives each
rule-change episode (rule B: water gives +2; rule A: the stored game), learning from every 8 real frames. Before it
learns from them, the frames are scored under the slow and the fast weights with shared noise (the evidence), and the
drink events among them are drawn with the fast weights.

    MAMBA_DETERMINISTIC=1 JAX_PLATFORMS=cpu PYTHONPATH=$PWD .venv/bin/python -m \
        artifacts.experiments.20261126_surprise_evidence.evidence run <eta> [smoke] | summary
"""
import os
os.environ.setdefault("JAX_PLATFORMS", "cpu")
import copy, importlib, json, sys, time
from pathlib import Path

import numpy as np
import torch

from saccade import model as M, train as TR
from saccade.eval import s1 as S

FC = importlib.import_module("artifacts.experiments.20261122_rule_change.fast_channel")
AI, C4, C5, S2 = FC.AI, FC.C4, FC.C5, FC.S2
HERE = Path(__file__).resolve().parent
RUN = HERE / "run"
DEV = FC.DEV
P, DRAWS, BLOCK, NOISE, N_EPISODES = FC.P, FC.DRAWS, 8, 4, 40
HUD0 = 63                                  # periphery cells 63-80 are the HUD (S2.hud_x)


def frame_losses(den, cfg, st, e, ts, seed, NOISE=1):
    """The world's own loss on target frames ts given their real past, per cell [len(ts), 82] (81 periphery cells, then
    lighting), averaged over NOISE draws (one per call in run, for memory): the target at a uniform signal level on the shortcut grid at the finest step,
    the context at the sampler's context signal, the target's glimpse blank (C4.samples' conditioning)."""
    c, Pe, rin, bp = st
    sc = cfg["edm"]["shortcut"]
    k = sc["k_max"]
    W = len(ts)
    stack = lambda a: torch.stack([a[0, t - P:t + 1] for t in ts]).repeat(NOISE, *([1] * (a.dim() - 1)))
    x0 = [stack(a) for a in Pe.parts()]
    g = torch.Generator(device=DEV).manual_seed(seed)
    noise = [torch.randn(x.shape, device=DEV, generator=g) for x in x0]
    s = torch.randint(0, k, (W * NOISE,), device=DEV, generator=g)
    tau = s.float() / k
    tc = sc["context_signal"] / k
    xin = [(1 - tc) * n + tc * x for x, n in zip(x0, noise)]
    xin[0][:, -1] = (1 - tau[:, None, None]) * noise[0][:, -1] + tau[:, None, None] * x0[0][:, -1]
    xin[2][:, -1] = (1 - tau[:, None]) * noise[2][:, -1] + tau[:, None] * x0[2][:, -1]
    xin[1][:, -1] = 0
    sg = torch.full((W * NOISE, P + 1), sc["context_signal"], device=DEV, dtype=torch.long); sg[:, -1] = s
    em = torch.full((W * NOISE, P + 1), k.bit_length() - 1, device=DEV, dtype=torch.long)
    code = M.shortcut_code(sg, em, k)
    m0 = st_memory(st, ts, NOISE)
    with TR.autocast(DEV, cfg):
        o = den(tuple(xin), (code, code), stack(c["prev_action"]), m0, stack(Pe.fix), stack(c["episode"]), stack(c["valid"]))
    w = (sc["ramp"][0] * tau + sc["ramp"][1])
    lp = w[:, None] * ((o[0][:, -1].float() - x0[0][:, -1].float()) ** 2).sum(-1)       # [W N, 81]
    lv = w * ((o[2][:, -1].float() - x0[2][:, -1].float()) ** 2).sum(-1)               # [W N]
    per = torch.cat([lp, lv[:, None]], 1).view(NOISE, W, 82).mean(0)
    return per


_MEM = {}


def st_memory(st, ts, NOISE=1):
    """The frozen belief's memory tokens and the record's read for the windows of ts, repeated over the noise draws."""
    model = _MEM["model"]
    c, Pe, rin, bp = st
    stack = lambda a: torch.stack([a[0, t - P:t + 1] for t in ts]).repeat(NOISE, *([1] * (a.dim() - 1)))
    with torch.no_grad():
        return (model.belief.memory(stack(bp)), stack(rin))


def drink_events(drink, rule):
    ups = [t for t in range(1, len(drink)) if drink[t] > drink[t - 1]]
    return [t for t in ups if t >= P and drink[t - 1] <= (7 if rule == "B" else 8)], ups


def run(eta, smoke=False):
    torch.backends.cudnn.benchmark = False
    model, cfg = AI.load(C5.CK); model.requires_grad_(False).eval()
    _MEM["model"] = model
    R = S2.load_readers(model, cfg)
    ck = torch.load(C5.CK, map_location="cpu", weights_only=False)
    o = cfg["optimizer"]
    den = model.denoiser
    # P1.5's own Adam second moments for the denoiser's weights (the optimizer state lists parameters in param_groups order)
    order = [prm for g in model.param_groups() for prm in g["params"]]
    ids = {id(prm): i for i, prm in enumerate(order)}
    state = ck["opt"]["state"]
    b2 = o["betas"][1]
    m0, v0, step0 = {}, {}, {}
    for n_, prm in den.named_parameters():
        stt = state[ids[id(prm)]]
        m0[n_], v0[n_], step0[n_] = stt["exp_avg"].to(DEV), stt["exp_avg_sq"].to(DEV), float(stt["step"])
        assert v0[n_].shape == prm.shape, n_
    del ck, state
    slow = copy.deepcopy(den).eval()
    slow.requires_grad_(False)
    start_state = {k: v.clone() for k, v in den.state_dict().items()}
    for prm in den.parameters():
        prm.requires_grad_(True)
    L = dict(np.load(S.LABELS / "s0_dev_labels.npz"))
    so = np.r_[0, np.cumsum(L["ep_T"] + 1)]
    dl = S.episodes(L)
    rises = [int((np.diff(L["s_body"][so[e]:so[e + 1], FC.DRINK].astype(int)) > 0).sum()) for e in range(len(dl))]
    eps = [e for e in range(len(dl)) if rises[e] >= 2][:2 if smoke else N_EPISODES]
    stored = {x["e"]: x for x in json.loads((FC.HERE / "fast_channel_units.json").read_text())}
    out_dir = RUN / f"eta_{eta:g}{'_smoke' if smoke else ''}"
    out_dir.mkdir(parents=True, exist_ok=True)
    checks = {"slow_draws_reproduced": [], "ruleA_replay_max_pixel_diff": 0}
    t0 = time.time()
    for n_e, e in enumerate(eps):
        ep = dl[e]
        for rule, extra in (("A", 0), ("B", 1)):
            if (out_dir / f"e{e}_{rule}.json").exists() and (out_dir / f"e{e}_{rule}.npz").exists():
                continue                                                 # resumable: this episode and rule are done
            frames, drink, rew, term, acts = FC.replay(ep.shard, ep.slot, extra)
            units, ups = drink_events(drink, rule)
            plus2 = [t for t in ups if drink[t] - drink[t - 1] == 2]
            st = FC.episode_state(model, cfg, frames, rew, term, acts, e)
            T = len(frames) - 1
            den.load_state_dict(start_state)
            m = {n_: x.clone() for n_, x in m0.items()}; v = {n_: x.clone() for n_, x in v0.items()}; nstep = 0; diverged = None
            dL = np.zeros((T + 1, 82), np.float32); Ls = np.zeros((T + 1, 82), np.float32)
            events = []
            light = st[1].v[0].float().cpu().numpy()
            tok = st[1].p[0].float()
            for a in range(P, T + 1, BLOCK):
                ts = list(range(a, min(a + BLOCK, T + 1)))
                ev = [t for t in units if t in ts]
                if ev:                                                   # 1. draws with the current fast weights
                    with torch.no_grad():
                        draws = np.stack([FC.drink_digit(R, *C4.samples(model, cfg, st, e, ev, dr)) for dr in range(DRAWS)], 1)
                        if smoke and rule == "B" and len(checks["slow_draws_reproduced"]) < 4:   # the slow draws reproduce the stored ones
                            fast_mod = model.denoiser; model.denoiser = slow
                            sd = np.stack([FC.drink_digit(R, *C4.samples(model, cfg, st, e, ev, dr)) for dr in range(DRAWS)], 1)
                            model.denoiser = fast_mod
                            ref = {u["t"]: u["drawn"] for u in stored[e].get("B", [])}
                            checks["slow_draws_reproduced"] += [bool(ref.get(t) == sd[i].tolist()) for i, t in enumerate(ev) if t in ref]
                    for i, t in enumerate(ev):
                        before = [u for u in plus2 if u < t]
                        events.append({"t": t, "prev": int(drink[t - 1]), "true": int(drink[t]), "drawn_fast": draws[i].tolist(),
                                       "earlier_plus2": len(before), "earlier_drinks": len([u for u in ups if u < t])})
                den.zero_grad(set_to_none=True)
                ls_sum, lf_sum = 0, 0
                for r in range(NOISE):                                   # 2. evidence before learning, one noise draw at a time
                    seed = 1_000_003 * (e + 1) + 7919 * a + r
                    with torch.no_grad():
                        ls = frame_losses(slow, cfg, st, e, ts, seed)
                    lf = frame_losses(den, cfg, st, e, ts, seed)
                    (lf.sum(-1).mean() / (81 * 16 + 8) / NOISE).backward()   # 3. the gradient for this block's step
                    ls_sum, lf_sum = ls_sum + ls / NOISE, lf_sum + lf.detach() / NOISE
                dL[ts] = (ls_sum - lf_sum).cpu().numpy(); Ls[ts] = ls_sum.cpu().numpy()
                nstep += 1
                b1 = o["betas"][0]
                with torch.no_grad():                                    # Adam continuing P1.5's moments (our fine-tune rule), no weight decay
                    for n_, prm in den.named_parameters():
                        if prm.grad is not None:
                            n_t = step0[n_] + nstep
                            m[n_].mul_(b1).add_(prm.grad, alpha=1 - b1)
                            v[n_].mul_(b2).addcmul_(prm.grad, prm.grad, value=1 - b2)
                            prm.sub_(eta * (m[n_] / (1 - b1 ** n_t)) / ((v[n_] / (1 - b2 ** n_t)).sqrt() + o["eps"]))
                    if diverged is None and not all(torch.isfinite(prm).all() for prm in den.parameters()):
                        diverged = a
                if diverged is not None:
                    break
            # the drink cell: the HUD cell whose real tokens change most at drink events
            chg = [int(HUD0 + (tok[t, HUD0:] - tok[t - 1, HUD0:]).abs().sum(-1).argmax()) for t in ups if t >= 1]
            np.savez_compressed(out_dir / f"e{e}_{rule}.npz", dL=dL, Ls=Ls, light=light)
            (out_dir / f"e{e}_{rule}.json").write_text(json.dumps({"e": e, "rule": rule, "T": T, "events": events, "changed_cell": chg, "diverged_at": diverged,
                                                                   "plus2": plus2, "ups": ups}) + "\n")
        print(n_e, e, f"{(time.time() - t0) / (n_e + 1):.1f} s/episode", flush=True)
    (out_dir / "checks.json").write_text(json.dumps(checks) + "\n")
    print(json.dumps(checks), flush=True)


def auroc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if not len(pos) or not len(neg):
        return None
    from scipy.stats import rankdata
    r = rankdata(np.concatenate([pos, neg]))                             # ties share their average rank
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def boot(per_ep, fn, reps=1000, seed=0):
    rng = np.random.default_rng(seed)
    keys = list(per_ep)
    vals = []
    for _ in range(reps):
        pick = rng.choice(len(keys), len(keys))
        v = fn([per_ep[keys[i]] for i in pick])
        if v is not None:
            vals.append(v)
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))] if vals else None


def summary():
    res = {}
    for d in sorted(RUN.glob("eta_*")):
        if d.name.endswith("_smoke") or not d.is_dir():
            continue
        runs = {}
        for j in sorted(d.glob("e*_?.json")):
            meta = json.loads(j.read_text())
            z = np.load(j.with_suffix(".npz"))
            runs[(meta["e"], meta["rule"])] = (meta, z["dL"], z["Ls"])
        cells = [c for (m, _, _) in runs.values() if m["rule"] == "A" for c in m["changed_cell"]]
        dcell = int(np.bincount(cells).argmax())
        share = float(np.mean(np.array(cells) == dcell))
        bands = (("0", 0, 0), ("1", 1, 1), ("2-3", 2, 3), ("4+", 4, 10 ** 6))
        per_ep = {}                                                      # episode -> list of (rule, count, dL, Ls, drawn, prev)
        for (e, rule), (m, dL, Ls) in runs.items():
            for ev in m["events"]:
                cnt = ev["earlier_plus2"] if rule == "B" else ev["earlier_drinks"]
                inc = [x - ev["prev"] for x in ev["drawn_fast"]]
                per_ep.setdefault(e, []).append((rule, cnt, float(dL[ev["t"], dcell]), float(Ls[ev["t"], dcell]), inc, ev["true"] - ev["prev"]))
        def band(rows, rule, lo, hi):
            v = [x[2] for r in rows for x in r if x[0] == rule and lo <= x[1] <= hi]
            return float(np.mean(v)) if v else None
        r1 = {}
        for rule in ("A", "B"):
            for name, lo, hi in bands:
                n = sum(1 for r in per_ep.values() for x in r if x[0] == rule and lo <= x[1] <= hi)
                r1[f"{rule}/{name}"] = {"n": n, "mean_evidence": band(per_ep.values(), rule, lo, hi),
                                         "ci95": boot(per_ep, lambda rows, rule=rule, lo=lo, hi=hi: band(rows, rule, lo, hi))}
        def diff(rows):
            b = [x[2] for r in rows for x in r if x[0] == "B" and x[1] >= 1]
            a = [x[2] for r in rows for x in r if x[0] == "A" and x[1] >= 1]
            return float(np.mean(b) - np.mean(a)) if b and a else None
        r1["B_confirmed_minus_A"] = {"mean": diff(per_ep.values()), "ci95": boot(per_ep, diff)}
        # reading 2: detectors
        pos_ev = [x for r in per_ep.values() for x in r if x[0] == "B" and x[1] >= 1]
        negA = [x for r in per_ep.values() for x in r if x[0] == "A" and x[1] >= 1]
        rng = np.random.default_rng(0)
        other_dL, other_Ls = [], []
        for (e, rule), (m, dL, Ls) in runs.items():
            evt = {ev["t"] for ev in m["events"]}
            rows = np.arange(P, m["T"] + 1)
            mask = np.ones((len(rows), 82), bool)
            for i, t in enumerate(rows):
                if t in evt:
                    mask[i, dcell] = False
            v1, v2 = dL[rows][mask], Ls[rows][mask]
            pick = rng.choice(len(v1), size=min(4000, len(v1)), replace=False)
            other_dL.append(v1[pick]); other_Ls.append(v2[pick])
        other_dL, other_Ls = np.concatenate(other_dL), np.concatenate(other_Ls)
        r2 = {"evidence_vs_ruleA": auroc([x[2] for x in pos_ev], [x[2] for x in negA]),
              "raw_error_vs_ruleA": auroc([x[3] for x in pos_ev], [x[3] for x in negA]),
              "evidence_vs_other_cells": auroc([x[2] for x in pos_ev], other_dL),
              "raw_error_vs_other_cells": auroc([x[3] for x in pos_ev], other_Ls),
              "raw_error_first_plus2_vs_other_cells": auroc([x[3] for r in per_ep.values() for x in r if x[0] == "B" and x[1] == 0], other_Ls),
              "positives": len(pos_ev), "negatives_ruleA": len(negA), "negatives_other_sampled": int(len(other_dL))}
        # reading 3: the override's content
        r3 = {}
        for rule in ("A", "B"):
            for name, lo, hi in bands + (("2+", 2, 10 ** 6),):
                incs = [i for r in per_ep.values() for x in r if x[0] == rule and lo <= x[1] <= hi for i in x[4]]
                r3[f"{rule}/{name}"] = {"draws": len(incs), "share_plus2": float(np.mean(np.array(incs) == 2)) if incs else None,
                                        "share_plus1": float(np.mean(np.array(incs) == 1)) if incs else None}
        # reading 4: elsewhere
        map_m, hud_m = [], []
        for (e, rule), (m, dL, Ls) in runs.items():
            rows = np.arange(P, m["T"] + 1)
            map_m.append(dL[rows, :HUD0].mean()); hud_m.append(np.delete(dL[rows, HUD0:81], dcell - HUD0, 1).mean())
        med = float(np.median([x[2] for x in pos_ev])) if pos_ev else None
        r4 = {"map_cells_mean_evidence": float(np.mean(map_m)), "other_hud_cells_mean_evidence": float(np.mean(hud_m)),
              "false_alarm_share_above_confirmed_median": float(np.mean(other_dL > med)) if med is not None else None,
              "confirmed_median_evidence": med}
        res[d.name] = {"drink_cell": dcell, "drink_cell_share_of_changes": share, "runs": len(runs),
                       "reading1_evidence": r1, "reading2_detectors": r2, "reading3_override": r3, "reading4_elsewhere": r4}
    (HERE / "summary.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "run":
        run(float(a[1]), "smoke" in a)
    else:
        summary()
