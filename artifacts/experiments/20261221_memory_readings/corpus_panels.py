"""Corpus design readings 3 and 4. (3) Evaluation panel size: per-world spread of the memory gain in Codex's
forecast-read fits (96 DEV worlds, 3 seeds averaged) -> the 95% half-width a paired panel of N worlds gives, overall
and per law condition. (4) How the varied laws change the expert's life: lives and damage events per 5,000-step
world against each law value (law-study corpus, 312 worlds), by player."""

import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
R = Path("artifacts/experiments/20261221_ap1_decision/run")
DATA = Path.home() / ".cache/saccade_runs/20261220_law_demand/data"
seeds = [53782, 53783, 53784]
S = {a: np.stack([np.load(R / f"output_{a}_{s}.npz")["dev_intact"] for s in seeds]).mean(0).sum(-1) for a in ("all", "none")}
gain = (S["all"] - S["none"]).mean(1)                                    # per world, nats per transition
varied = np.array([bool(r) for g in range(37, 41) for r in json.load(open(DATA / f"batch{g}.json"))["rules"]])
res = {"panel": {}, "laws": {}}
for name, sel in (("all", np.ones_like(varied)), ("standard", ~varied), ("varied", varied)):
    g = gain[sel]
    sd = g.std(ddof=1)
    res["panel"][name] = dict(worlds=int(sel.sum()), mean_gain=float(g.mean()), sd_between_worlds=float(sd),
                              half_width={n: float(1.96 * sd / np.sqrt(n)) for n in (24, 48, 96, 128, 256)})
rows = []
for g in range(28, 41):
    m, b = np.load(DATA / f"meta{g}.npz"), json.load(open(DATA / f"batch{g}.json"))
    for j in range(24):
        v = m["valid"][j]
        lives = len(np.unique(m["life"][j][v]))
        dmg = int(((m["reward"][j][v] < -0.01) & ~m["done"][j][v]).sum())
        rows.append(dict(eps=round(b["eps"][j], 2), lives=lives, damage=dmg, **b["rules"][j]))
laws = ["thirst_period", "hunger_period", "fatigue_period", "recover_period", "zombie_damage"]
for e in sorted({r["eps"] for r in rows}):
    std = [r for r in rows if r["eps"] == e and not any(k in r for k in laws)]
    var = [r for r in rows if r["eps"] == e and any(k in r for k in laws)]
    out = dict(standard=dict(worlds=len(std), lives=float(np.mean([r["lives"] for r in std])), damage=float(np.mean([r["damage"] for r in std]))),
               varied=dict(worlds=len(var), lives=float(np.mean([r["lives"] for r in var])), damage=float(np.mean([r["damage"] for r in var]))))
    for k in laws:
        vals = sorted({r[k] for r in var})
        out[k] = {str(v): dict(worlds=sum(r[k] == v for r in var), lives=float(np.mean([r["lives"] for r in var if r[k] == v])))
                  for v in vals}
    res["laws"][str(e)] = out
(HERE / "corpus_panels.json").write_text(json.dumps(res, indent=1) + "\n")
print(json.dumps(res["panel"], indent=1))
for e, o in res["laws"].items():
    print("eps", e, "standard", o["standard"], "varied", o["varied"])
    for k in laws:
        print("   ", k, {v: (d["worlds"], round(d["lives"], 1)) for v, d in o[k].items()})
