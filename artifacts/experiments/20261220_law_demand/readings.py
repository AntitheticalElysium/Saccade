"""PLAN.md readings. demand: Stage A's criterion on the corpus itself (test batches' varied worlds, labels from
demand.py label). arms: Stage B/C, per-cell flow error at the law-stake cells and the G1 guards, arm against control,
whole-world bootstrap.

    python readings.py demand
    python readings.py arms oracle [read ...]
    python readings.py hud
"""

import json
import sys
from importlib import import_module
from pathlib import Path
import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
CFG = yaml.safe_load((HERE / "config.yaml").read_text())
DM = import_module("artifacts.experiments.20261220_law_demand.demand")
TEST = CFG["data"]["test_batches"]
CLASSES = ("window", "life", "earlier_life", "none")


def labels():
    ev = []
    for g in TEST:
        z = np.load(HERE / "run" / f"label{g}.npz")
        stake = z["stake_p"] + z["stake_v"]
        vis = stake > 0
        lane, law, t, life = (z[k].astype(int)[vis] for k in ("lane", "law", "t", "life"))
        ev.append(dict(world=24 * g + lane, frame=z["frame"].astype(int)[vis], law=law, stake=stake[vis],
                       cls=DM.classify(lane, t, law, life), cells=z["cells"][vis].astype(np.float32),
                       lane=lane, life=life, varied=z["varied"], lives=z["lives"], g=g))
    return ev


def demand():
    ref = json.loads((HERE / "demand.json").read_text())["yields"]
    ev = labels()
    pos = sum(int(e["varied"].sum()) * DM.T for e in ev)
    cls = np.concatenate([e["cls"] for e in ev])
    stake = np.concatenate([e["stake"] for e in ev])
    mem = float(stake[(cls == 1) | (cls == 2)].sum() / pos)
    early = float(stake[cls == 2].sum() / pos)
    later = sum(int(e["lives"][n].max()) for e in ev for n in np.flatnonzero(e["varied"]))
    hit = sum(len({(a, b) for a, b in zip(e["lane"][e["cls"] == 2], e["life"][e["cls"] == 2])}) for e in ev)
    res = {"varied_positions": pos, "memory_stake": mem, "earlier_life_stake": early,
           "memory_ratio_to_yields": mem / ref["memory_stake"], "earlier_ratio_to_yields": early / ref["earlier_life_stake"],
           "later_lives": later, "later_lives_with_earlier_life_event": hit,
           "by_law": {DM.NAMES[k]: {c: float(stake[(np.concatenate([e["law"] for e in ev]) == k) & (cls == j)].sum() / pos)
                                    for j, c in enumerate(CLASSES)} for k in np.unique(np.concatenate([e["law"] for e in ev]))}}
    res["criterion"] = {"memory_10x": res["memory_ratio_to_yields"] >= 10, "earlier_10x": res["earlier_ratio_to_yields"] >= 10,
                        "most_later_lives": hit > later / 2}
    (HERE / "corpus_demand.json").write_text(json.dumps(res, indent=1) + "\n")
    return res


def load_eval(arm):
    z = np.load(HERE / "run" / f"eval_{arm}.npz")
    return {int(w): {k: z[f"{k}_{w}"].astype(np.float32) for k in ("p", "v", "g", "seen")} for w in z["worlds"]}


def triples(ev, thr):
    """(world, frame, cell, law, class) of every law-stake cell."""
    out = []
    for e in ev:
        i, c = np.nonzero(e["cells"] > thr)
        out.append(np.stack([e["world"][i], e["frame"][i], c, e["law"][i], e["cls"][i]], 1))
    return np.concatenate(out)


def boot_ratio(worlds, num, den, n, seed=0):
    """Ratio of sums, resampling whole worlds."""
    u = np.unique(worlds)
    idx = {w: np.flatnonzero(worlds == w) for w in u}
    ns, ds = np.array([num[idx[w]].sum() for w in u]), np.array([den[idx[w]].sum() for w in u])
    rng = np.random.default_rng(seed)
    pick = rng.integers(len(u), size=(n, len(u)))
    r = ns[pick].sum(1) / ds[pick].sum(1)
    return float(ns.sum() / ds.sum()), float(np.quantile(r, 0.025)), float(np.quantile(r, 0.975))


def arms(names):
    ev = labels()
    tri = triples(ev, CFG["evaluation"]["stake_cell"])
    varied = {24 * e["g"] + n: bool(e["varied"][n]) for e in ev for n in range(24)}
    base = load_eval("control")
    nb = CFG["evaluation"]["bootstrap"]
    res = {"stake_cells": int(len(tri))}

    def at(E):
        return np.array([E[w]["p"][f, c] if E[w]["seen"][f] else np.nan for w, f, c in tri[:, :3]])

    b = at(base)
    for name in names:
        E = load_eval(name)
        a = at(E)
        ok = ~np.isnan(a) & ~np.isnan(b)
        r = {"all": boot_ratio(tri[ok, 0], a[ok], b[ok], nb)}
        for k in np.unique(tri[:, 3]):
            for j, cname in enumerate(CLASSES):
                s = ok & (tri[:, 3] == k) & (tri[:, 4] == j)
                if s.sum() >= 50:
                    r[f"{DM.NAMES[k]}/{cname}"] = boot_ratio(tri[s, 0], a[s], b[s], nb) + (int(s.sum()),)
        for j, cname in enumerate(CLASSES):
            s = ok & (tri[:, 4] == j)
            if s.any():
                r[cname] = boot_ratio(tri[s, 0], a[s], b[s], nb) + (int(s.sum()),)
        stake = {(w, f) for w, f in tri[:, :2]}
        guards = {}
        for part in ("p", "v", "g"):
            for group in ("standard", "varied_no_stake"):
                ws, num, den = [], [], []
                for w in base:
                    if (group == "standard") == varied[w]:
                        continue
                    seen = base[w]["seen"] > 0
                    if group == "varied_no_stake":
                        seen &= ~np.isin(np.arange(len(seen)), [f for ww, f in stake if ww == w])
                    x = E[w][part][seen].mean(-1) if part == "p" else E[w][part][seen]
                    y = base[w][part][seen].mean(-1) if part == "p" else base[w][part][seen]
                    ws.append(np.full(len(x), w))
                    num.append(x)
                    den.append(y)
                guards[f"{part}/{group}"] = boot_ratio(np.concatenate(ws), np.concatenate(num), np.concatenate(den), nb)
        r["guards"] = guards
        lo = r["all"][2]
        r["criterion"] = {"reduction": 1 - r["all"][0], "reduction_ci": [1 - r["all"][2], 1 - r["all"][1]],
                          "pass_reduction": (1 - r["all"][0]) >= 0.25 and lo < 1,
                          "pass_guards": all(v[0] <= 1.01 for k, v in guards.items() if k.endswith("standard"))}
        res[name] = r
    (HERE / f"arms_{'_'.join(names)}.json").write_text(json.dumps(res, indent=1) + "\n")
    return res


def switches(arm="read"):
    """Stage C: the read's source dependence on the varied test worlds' law-stake cells (on vs denied, on vs earlier
    lives denied), and the share of the oracle's gain the read recovers, by evidence class."""
    ev = labels()
    tri = triples(ev, CFG["evaluation"]["stake_cell"])
    nb = CFG["evaluation"]["bootstrap"]
    E = {k: load_eval(k) for k in ("control", "oracle", arm, f"{arm}_deny", f"{arm}_no_earlier")}

    def at(X):
        return np.array([X[w]["p"][f, c] if w in X and X[w]["seen"][f] else np.nan for w, f, c in tri[:, :3]])

    v = {k: at(X) for k, X in E.items()}
    ok = np.all([~np.isnan(x) for x in v.values()], 0)
    res = {}
    for j, cname in [(None, "all")] + list(enumerate(CLASSES)):
        s_ = ok if j is None else ok & (tri[:, 4] == j)
        if s_.sum() < 50:
            continue
        w = tri[s_, 0]
        res[cname] = {"cells": int(s_.sum()),
                      "deny_over_on": boot_ratio(w, v[f"{arm}_deny"][s_], v[arm][s_], nb),
                      "no_earlier_over_on": boot_ratio(w, v[f"{arm}_no_earlier"][s_], v[arm][s_], nb),
                      "read_over_control": boot_ratio(w, v[arm][s_], v["control"][s_], nb),
                      "oracle_over_control": boot_ratio(w, v["oracle"][s_], v["control"][s_], nb),
                      "recovered": float((v["control"][s_].sum() - v[arm][s_].sum()) /
                                         max(v["control"][s_].sum() - v["oracle"][s_].sum(), 1e-12))}
    (HERE / f"switches_{arm}.json").write_text(json.dumps(res, indent=1) + "\n")
    return res


def hud_events(arm="oracle"):
    """Every HUD counter change (cells 63-66, periphery token change > 0.1; the distribution is bimodal, 98th
    percentile 0.70 against a median of 0), on standard and varied test worlds: control error at the change and one
    frame either side, and arm/control. On standard worlds the arm's law input is zero, so arm/control there is
    training-trajectory difference only."""
    TL = import_module("artifacts.experiments.20261220_law_demand.train")
    E = {k: load_eval(k) for k in ("control", arm)}
    hud = np.array([63, 64, 65, 66])
    acc = {}
    for w in sorted(E["control"]):
        p = np.asarray(TL.R.data(w).raw["p"]).astype(np.float32)
        d = np.zeros((len(p), 4), np.float32)
        d[1:] = ((p[1:, hud] - p[:-1, hud]) ** 2).mean(-1)
        seen = E["control"][w]["seen"] > 0
        group = "varied" if TL.law_vector(w).any() else "standard"
        t, c = np.nonzero(d[: len(seen)] > 0.1)
        for sh in (-1, 0, 1):
            tt = t + sh
            ok = (tt >= 0) & (tt < len(seen))
            ok[ok] &= seen[tt[ok]]
            a = acc.setdefault((group, sh), [0.0, 0.0, 0])
            a[0] += float(E["control"][w]["p"][tt[ok], hud[c[ok]]].sum())
            a[1] += float(E[arm][w]["p"][tt[ok], hud[c[ok]]].sum())
            a[2] += int(ok.sum())
        quiet = seen[:, None] & (d[: len(seen)] <= 0.1)
        a = acc.setdefault((group, "quiet"), [0.0, 0.0, 0])
        a[0] += float(E["control"][w]["p"][:, hud][quiet].sum())
        a[1] += float(E[arm][w]["p"][:, hud][quiet].sum())
        a[2] += int(quiet.sum())
    res = {f"{g}/{sh}": {"cells": n, "control": c_ / n, f"{arm}_over_control": o / c_} for (g, sh), (c_, o, n) in acc.items()}
    (HERE / f"hud_events_{arm}.json").write_text(json.dumps(res, indent=1) + "\n")
    return res


if __name__ == "__main__":
    out = (demand() if sys.argv[1] == "demand" else switches() if sys.argv[1] == "switches"
           else hud_events() if sys.argv[1] == "hud" else arms(sys.argv[2:]))
    print(json.dumps(out, indent=1))
