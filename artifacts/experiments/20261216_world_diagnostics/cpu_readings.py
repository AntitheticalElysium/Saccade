"""CPU readings from saved S1 samples and labels (AP1 world 1, checkpoint 10). No model forward except the frozen reader.

1. Danger at one step from real history. ap1_replay.draw samples the next reward and termination from the outcome
   head on the belief BEFORE the frame (forecast), so S1's generated outcomes test that head's calibration on real
   histories directly. Negative rewards and deaths, real against generated, by the situation at t-1.
2. Creatures at one step: is a creature visible at t-1 still drawn near its place at t? Split by whether the real one
   moved, by kind and by light. Reader = S1's frozen checkpoint-bound reader on generated tokens; truth from labels.
3. Changed places (Codex's 310 rows, S1-independent-checks/stale_rows.npz): does what was drawn follow the evidence
   count or the recency? Columns: episode, t, cell, old, new, n_old, n_new, gap, exact pose, intact, prior, zero record,
   held.
"""

import json
from pathlib import Path

import numpy as np
import torch

from saccade.eval import ap1_metrics as AM, gates as G, s1 as S

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
RUNS = {"eye": ROOT / "artifacts/saccade_ap1/p1_world1/s1",
        "uniform": ROOT / "artifacts/experiments/20261216_s1_dissection/run/s1_uniform"}
STALE = Path("/tmp/claude-1000/s/311812486044/scratchpad/codex_s1/stale_rows.npz")
L = dict(np.load(S.LABELS / "s0_dev_labels.npz"))
T_ = L["ep_T"].astype(int)
STATE0 = np.r_[0, np.cumsum(T_ + 1)][:-1]                                  # frame t of episode e: STATE0[e] + t
TRANS0 = np.r_[0, np.cumsum(T_)][:-1]                                     # transition into frame t: TRANS0[e] + t - 1
KIND_ID = {k: i + 1 for i, k in enumerate(G.KINDS)}                       # reader kind classes: 0 background


def near(e, t, kind, radius):
    """Any live `kind` within Chebyshev `radius` of the player at frame t."""
    s = STATE0[e] + t
    d = np.abs(L[f"s_{kind}_p"][s] - L["s_pos"][s][:, None]).max(-1)
    return (L[f"s_{kind}_m"][s] & (d <= radius)).any(-1)


def danger(run):
    z = np.load(run / "results.samples.npz")
    ep, ts, r, term = z["episode"], z["time"], z["generated_r"], z["generated_term"]
    s, tr = STATE0[ep] + ts, TRANS0[ep] + ts - 1
    body0 = L["s_body"][s - 1]
    # The same event on both sides: a negative reward (Codex 12-16: a health drop with an achievement nets positive;
    # 21 of 594 real drops in these moments were masked, so drops against negative draws mismatched).
    real_drop, gen_drop = L["t_reward"][tr] < 0, r < 0
    real_term, gen_term = L["t_terminated"][tr], term.astype(bool)
    ctx = {
        "all": np.ones(len(ep), bool),
        "zombie adjacent": near(ep, ts - 1, "zombies", 1),
        "zombie within 3": near(ep, ts - 1, "zombies", 3),
        "arrow within 2": near(ep, ts - 1, "arrows", 2),
        "skeleton within 4": near(ep, ts - 1, "skeletons", 4),
        "food, drink or energy at 0": (body0[:, 1:] == 0).any(1),
        "health 3 or less": body0[:, 0] <= 3,
        "night (light < 0.5)": L["s_light"][s - 1] < 0.5,
        "asleep": L["s_sleep"][s - 1],
    }
    ctx["none of these"] = ~np.any([v for k, v in ctx.items() if k not in ("all", "night (light < 0.5)")], 0)
    out = {}
    for name, m in ctx.items():
        out[name] = dict(
            moments=int(m.sum()),
            negative_reward=AM.measure(gen_drop.astype(float), m, ep, real_drop.astype(float)),
            death=AM.measure(gen_term.astype(float), m, ep, real_term.astype(float)),
        )
    return out


def creatures(run, reader):
    z = np.load(run / "results.samples.npz")
    ep, ts = z["episode"], z["time"]
    kinds = []
    for c in range(0, len(ep), 4096):
        x = torch.cat([torch.from_numpy(z["generated_p"][c:c + 4096, :63]).float(),
                       torch.from_numpy(z["generated_v"][c:c + 4096]).float()[:, None].expand(-1, 63, -1)], -1)
        with torch.no_grad():
            kinds.append(reader(x.flatten(0, 1))["kind"].argmax(-1).view(-1, 63).numpy())
    kinds = np.concatenate(kinds)
    rows = []                                                              # one per (query, kind) opportunity
    for i, (e, t) in enumerate(zip(ep, ts)):
        s0, s1 = STATE0[e] + t - 1, STATE0[e] + t
        p0, p1 = L["s_pos"][s0], L["s_pos"][s1]
        for kind in G.KINDS:
            m0, m1 = L[f"s_{kind}_m"][s0], L[f"s_{kind}_m"][s1]
            rel0 = L[f"s_{kind}_p"][s0] - p0
            vis = m0 & (np.abs(rel0) <= [3, 4]).all(-1)
            if vis.sum() != 1:
                continue
            j = int(np.flatnonzero(vis)[0])
            here = L[f"s_{kind}_p"][s0][j] - p1                            # its t-1 place in frame t's view
            if not ((np.abs(here) <= [2, 3]).all() and here.any()):
                continue
            cells = [31 + (here[0] + a) * 9 + here[1] + b for a in (-1, 0, 1) for b in (-1, 0, 1)]
            cells = [c for c in cells if c != 31]
            moved = bool(m1[j]) and bool((L[f"s_{kind}_p"][s1][j] != L[f"s_{kind}_p"][s0][j]).any())
            real = bool(m1[j]) and bool((np.abs(L[f"s_{kind}_p"][s1][j] - L[f"s_{kind}_p"][s0][j]) <= 1).all())
            rows.append((i, e, KIND_ID[kind], moved, bool(m1[j]), real,
                         bool((kinds[i, cells] == KIND_ID[kind]).any()), L["s_light"][s1] < 0.5))
    a = np.array(rows, dtype=object)
    q, e, k, moved, alive, real, hit, dark = (a[:, j].astype(int if j < 3 else bool) for j in range(8))
    out = {}
    for kind, kid in KIND_ID.items():
        for name, m in [("all", k == kid), ("real one stayed", (k == kid) & alive & ~moved),
                        ("real one moved", (k == kid) & moved), ("real one gone", (k == kid) & ~alive),
                        ("day", (k == kid) & ~dark), ("night", (k == kid) & dark)]:
            out[f"{kind}: {name}"] = dict(opportunities=int(m.sum()),
                                          generated_hit=AM.measure(hit.astype(float), m, e, real.astype(float)))
    return out


def stale():
    x = np.load(STALE)["x"]
    ep, old, new, n_old, n_new, gap, exact = x[:, 0], x[:, 3], x[:, 4], x[:, 5], x[:, 6], x[:, 7], x[:, 8].astype(bool)
    arms = dict(intact=x[:, 9], prior=x[:, 10], zero_record=x[:, 11], held=x[:, 12])
    frac = n_new / (n_old + n_new)
    bins = [("new seen < 1/3 of the time", frac < 1 / 3), ("1/3 to 1/2", (frac >= 1 / 3) & (frac < .5)),
            ("1/2 to 2/3", (frac >= .5) & (frac < 2 / 3)), ("2/3 or more", frac >= 2 / 3)]
    out = {"rows": len(x), "episodes": int(len(np.unique(ep)))}
    for name, m in bins + [("exact pose", exact), ("shifted pose", ~exact), ("gap 9-32", gap <= 32),
                           ("gap over 32", gap > 32)]:
        out[name] = {"n": int(m.sum()), "mean new fraction": float(frac[m].mean()) if m.any() else None,
                     **{arm: dict(new=float((v[m] == new[m]).mean()), old=float((v[m] == old[m]).mean()))
                        for arm, v in arms.items() if m.any()}}
    # Logistic fit: P(intact draws new) ~ logit(new fraction) + log(gap) + exact (Newton-Raphson, no extra package).
    X = np.column_stack([np.ones(len(x)), np.log(n_new / n_old), np.log(gap), exact.astype(float)])
    y = (arms["intact"] == new).astype(float)
    w = np.zeros(X.shape[1])
    for _ in range(50):
        p = 1 / (1 + np.exp(-X @ w))
        H = X.T @ (X * (p * (1 - p))[:, None]) + 1e-6 * np.eye(X.shape[1])
        w += np.linalg.solve(H, X.T @ (y - p))
    se = np.sqrt(np.diag(np.linalg.inv(H)))
    out["logistic: P(new) ~ log(n_new / n_old) + log(gap) + exact"] = {
        n: dict(coef=float(c), se=float(s_)) for n, c, s_ in zip(("intercept", "log count ratio", "log gap", "exact pose"), w, se)}
    return out


def main():
    reader = S.load_reader(RUNS["eye"] / "results.reader.pt", ROOT / "artifacts/saccade_ap1/p1_world1/ckpt_10.pt", "cpu")
    res = {"danger": {k: danger(v) for k, v in RUNS.items()},
           "creatures": {k: creatures(v, reader) for k, v in RUNS.items()},
           "stale": stale()}
    (HERE / "cpu_readings.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    for k in ("all", "zombie adjacent", "arrow within 2", "food, drink or energy at 0", "none of these"):
        d = res["danger"]["eye"][k]
        print(f"{k:28} n {d['moments']:6d} negative gen {d['negative_reward']['mean']:.4f} real {d['negative_reward']['reference']:.4f}"
              f"  death gen {d['death']['mean']:.4f} real {d['death']['reference']:.4f}")
    for k, v in res["creatures"]["eye"].items():
        g = v["generated_hit"]
        if g:
            print(f"{k:28} n {v['opportunities']:6d} gen {g['mean']:.3f} real {g['reference']:.3f}")
    print(json.dumps(res["stale"], indent=1)[:2500])


if __name__ == "__main__":
    main()
