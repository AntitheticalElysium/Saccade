"""AP1 world 1's S1 (evaluation version 4) against P1.5 and P1.6 (version 3), section by section, from the saved
results only. Prints every table of RESULTS.md. P1.5 - P1.6 is the run-to-run yardstick where both exist. When present,
"AP1-u" is the same checkpoint's S1 with the eye held uniform (s1_uniform.py), and the P1.5 / P1.6 rows of the place and
movement panels come from baseline_panels.py.

    python3 artifacts/experiments/20261216_s1_dissection/compare.py
"""

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
RUNS = {"AP1": "artifacts/saccade_ap1/p1_world1/s1/results.json",
        "P1.5": "artifacts/experiments/20261116_p15/run/s1/results.json",
        "P1.6": "artifacts/experiments/20261120_p16/run/s1/results.json",
        "AP1-u": "artifacts/experiments/20261216_s1_dissection/run/s1_uniform/results.json"}
ACH = ["collect_wood", "place_table", "eat_cow", "collect_sapling", "collect_drink", "make_wood_pickaxe", "make_wood_sword",
       "place_plant", "defeat_zombie", "collect_stone", "place_stone", "eat_plant", "defeat_skeleton", "make_stone_pickaxe",
       "make_stone_sword", "wake_up", "place_furnace", "collect_coal", "collect_iron", "collect_diamond", "make_iron_pickaxe",
       "make_iron_sword"]                                         # craftax_classic.constants.Achievement order
HUD = ["health", "food", "drink", "energy", "wood", "stone", "coal", "iron", "diamond", "sapling", "wood_pickaxe",
       "stone_pickaxe", "iron_pickaxe", "wood_sword", "stone_sword", "iron_sword"]   # s_body then Inventory fields
D = {k: json.loads((ROOT / v).read_text()) for k, v in RUNS.items() if (ROOT / v).exists()}
B = ROOT / "artifacts/experiments/20261216_s1_dissection/run/baseline_panels.json"
B = json.loads(B.read_text()) if B.exists() else None


def seeds_mean(arm_list, f):
    return np.mean([f(s) for s in arm_list], 0)


def row(name, vals, fmt="{:.3f}"):
    a, p5, p6, *u = vals
    print(f"  {name:22} " + " ".join(fmt.format(x) for x in (a, p5, p6, *u)) + f"  {a - (p5 + p6) / 2:+.3f}" +
          "".join(f" {x - (p5 + p6) / 2:+.3f}" for x in u) + f"  |P1.5-P1.6| {abs(p5 - p6):.3f}")


print("S1.1 perception, trained encoder, recall at night (2 probe seeds); columns " + " ".join(D) +
      ", then AP1 (and AP1-u) - mean(P)")
for stratum in ("night_r1_2", "night_r1_4"):
    keys = list(D["AP1"]["s1_1"]["trained"][0][stratum])
    for k in keys:
        row(f"{stratum[6:]} {k}", [seeds_mean(d["s1_1"]["trained"], lambda s: s[stratum][k]["est"]) for d in D.values()])

print("\nS1.2 belief probe: achievement AP (2 seeds)")
A = {k: seeds_mean(d["s1_2"]["belief"], lambda s: [a["ap"] for a in s["achievements"]]) for k, d in D.items()}
for i, n in enumerate(ACH):
    row(n, [A[k][i] for k in D])
print("\nS1.2 HUD exact (belief / current percept / last 8 steps), mean over 16 and over health-food-drink-energy")
for arm in ("belief", "control_current_percept", "control_last_8_steps"):
    H = {k: seeds_mean(d["s1_2"][arm], lambda s: [h["est"] for h in s["hud_exact"]]) for k, d in D.items()}
    row(f"{arm[:20]} all 16", [H[k].mean() for k in D])
    row(f"{arm[:20]} body 4", [H[k][:4].mean() for k in D])
    if arm == "belief":
        for i, n in enumerate(HUD):
            row(f"  belief {n}", [H[k][i] for k in D])
print("\nS1.2 departed creatures, belief AP by steps since last seen (zombies, cows, skeletons, arrows)")
for kind in ("zombies", "cows", "skeletons", "arrows"):
    for stratum in ("1-4", "5-8", "9-16", "17-64"):
        row(f"{kind} {stratum}", [seeds_mean(d["s1_2"]["belief"], lambda s: s["departed"][kind]["ap_by_stratum"][stratum])
                                  for d in D.values()])

print("\nS1.3 generated vs real: classifier accuracy (0.5 = indistinguishable), and its power controls")
for k, d in D.items():
    s = d["s1_3"]
    print(f"  {k:5} generated {s['c2st_generated']['accuracy']:.3f}  " +
          "  ".join(f"{p} {v['accuracy']:.3f}" for p, v in s["power"].items()))
print("S1.3 mean visible count, generated / real (reader)")
for kind in ("zombies", "cows", "skeletons", "arrows"):
    print(f"  {kind:10}", "  ".join(f"{k} {d['s1_3']['reader_counts'][kind]['generated']['est']:.3f}/"
                                     f"{d['s1_3']['reader_counts'][kind]['real']['est']:.3f}" for k, d in D.items()))
print("S1.3 reactive calibration (real next percept)")
for k, d in D.items():
    c = d["s1_3"]["calibration"]
    print(f"  {k:5} reward nll {c['reward']['nll']['est']:.5f} ece {c['reward']['ece']:.5f}  "
          f"continuation nll {c['continuation']['nll']['est']:.2e}")

print("\nS1.4 glimpse likelihood (nats/pixel) and the same crops' baselines")
for k, d in D.items():
    t, b = d["s1_4"]["tsp_nats_per_pixel"], d["s1_4"]["baselines"]
    print(f"  {k:5} all {t['all']['est']:.3f} day {t['day']['est']:.3f} night {t['night']['est']:.3f}  "
          f"copy_previous {b['copy_previous']['dev_nats_per_pixel']:.3f}  ratio {t['all']['est'] / b['copy_previous']['dev_nats_per_pixel']:.3f}")

a = D["AP1"]
print("\nAP1 only: eye (published) against the paired uniform history, forecast nll")
for k, v in a["eye"]["outcome"].items():
    print(f"  {k:15} eye {v['nll']['est']:.5f} uniform {v['uniform_nll']['est']:.5f} delta {v['delta_nll']['est']:+.5f} "
          f"(se {v['delta_nll']['se']:.5f})")
g = np.array(a["eye"]["gaze_counts"], float)
g /= g.sum()
print(f"  gaze share: HUD rows 6-7 {g[5:].sum():.3f} (uniform 0.286); player window (3,4) {g[2, 3]:.3f}; "
      f"row 7 {g[6].sum():.3f}")
print("Place memory, ground accuracy of generated cells by cohort (the same 4,096 moments; each world's own reader), "
      "and periphery MSE against the real percept")
for name, x in a["s1_ap1"]["place"].items():
    if not x["ground_from_real"]:
        continue
    pr = x["prior"]["sensed_minus_control_mse"]
    line = (f"  {name:32} n {x['ground_from_real']['n']:6d}  AP1 real {x['ground_from_real']['mean']:.3f} "
            f"gen {x['ground_from_generated']['mean']:.3f} mse {pr['mean']:.4f} (empty store {pr['reference']:.4f})")
    if "AP1-u" in D:
        y = D["AP1-u"]["s1_ap1"]["place"][name]
        line += f"  AP1-u gen {y['ground_from_generated']['mean']:.3f} mse {y['prior']['sensed_minus_control_mse']['mean']:.4f}"
    for k, b in (B or {}).items():
        z = b["place"][name]
        line += (f"  {k} real {z['ground_from_real']['mean']:.3f} gen {z['ground_from_generated']['mean']:.3f} "
                 f"mse {z['periphery_mse']['mean']:.4f}")
    print(line)
print("Movement read from generated frames (exact camera shift; AP1 from the sensed displacement or the held address, "
      "P1.5 / P1.6 from the action alone)")
mv = {"AP1 real": a["s1_ap1"]["movement"]["real"], "AP1 sensed": a["s1_ap1"]["movement"]["sensed"],
      "AP1 held": a["s1_ap1"]["paired_movement"]["held"]}
if "AP1-u" in D:
    mv["AP1-u sensed"] = D["AP1-u"]["s1_ap1"]["movement"]["sensed"]
for k, b in (B or {}).items():
    mv[f"{k} real"], mv[f"{k} generated"] = b["movement"]["real"], b["movement"]["generated"]
for src, m in mv.items():
    print(f"  {src:14} exact {m['exact']['mean']:.3f} open {m['open']['mean']:.3f} blocked {m['blocked']['mean']:.3f} "
          f"stationary {m['stationary']['mean']:.3f} confident {m['confident']['mean']:.3f} "
          f"(n active {m['exact']['n']}, open {m['open']['n']})")
f = a["s1_ap1"]["engine_forks"]
print("AP1 only: 192 engine forks, held address:", {k: round(f[k]["mean"], 3) for k in
      ("open", "blocked", "both_open_blocked", "two_open", "stationary", "interaction_and_wait", "best_immediate_reward",
       "reward_regret", "random_regret")})
