"""C: how often each law's consequence recurs within a life of AP1's own corpus, and at what delays (PLAN.md).
Usage: python recurrence.py  ->  run/recurrence.json"""
import json
from pathlib import Path

import numpy as np
from craftax.craftax_classic.constants import BlockType
from craftax.craftax_classic.envs.craftax_state import Inventory

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DO, PLACE_PLANT = 5, 10
FACE = {1: (0, -1), 2: (0, 1), 3: (-1, 0), 4: (1, 0)}          # player_direction -> (row, col) offset (constants.DIRECTIONS)
SAPLING = list(Inventory.__dataclass_fields__).index("sapling")


def main():
    L = np.load(ROOT / "artifacts/eda/s0/s0_train_labels.npz")
    T, eps = L["ep_T"].astype(int), np.round(L["ep_eps"].astype(float), 3)
    s_off, t_off = np.r_[0, np.cumsum(T + 1)][:-1], np.r_[0, np.cumsum(T)][:-1]
    ep = np.repeat(np.arange(len(T)), T)
    step = np.arange(T.sum()) - t_off[ep]
    sb = s_off[ep] + step; sa = sb + 1
    act = L["t_action"].astype(int)
    body, pos, dirn = L["s_body"].astype(int), L["s_pos"].astype(int), L["s_dir"].astype(int)
    view, sleep = L["s_view"], L["s_sleep"]
    d = body[sa] - body[sb]                                              # health, food, drink, energy
    fo = np.array([FACE.get(int(k), (0, 0)) for k in range(5)])[dirn[sb]]
    face_view = view[sb, 3 + fo[:, 0], 4 + fo[:, 1]]
    face_world = pos[sb] + fo

    def killed(kind):
        p, m = L[f"s_{kind}_p"].astype(int), L[f"s_{kind}_m"]
        at_face = (p[sb] == face_world[:, None]).all(-1) & m[sb] & ~m[sa]
        return (act == DO) & at_face.any(-1)

    zp, zm, zc = L["s_zombies_p"].astype(int), L["s_zombies_m"], L["s_zombies_cd"]
    adj = (np.abs(zp[sb] - pos[sb][:, None]).sum(-1) == 1) & zm[sb]
    zombie_hit = (d[:, 0] <= -2) & (adj & (zc[sa] == 5)).any(-1)
    events = {
        "cow_eaten": killed("cows"),
        "plant_eaten": (act == DO) & (face_view == BlockType.RIPE_PLANT.value),
        "water_drunk": (act == DO) & (face_view == BlockType.WATER.value),
        "hunger_tick": d[:, 1] < 0,
        "thirst_tick": d[:, 2] < 0,
        "fatigue_tick": (d[:, 3] < 0) & ~sleep[sb],
        "recover_tick": d[:, 0] == 1,
        "zombie_hit": zombie_hit,
        "arrow_hit": (d[:, 0] <= -2) & ~zombie_hit,
        "zombie_killed": killed("zombies"),
        "skeleton_killed": killed("skeletons"),
    }
    reveal = {"cow_eaten": body[sb, 1] <= 3, "plant_eaten": body[sb, 1] <= 5, "water_drunk": body[sb, 2] <= 8}
    placed = (act == PLACE_PLANT) & (L["s_inv"][sa, SAPLING] < L["s_inv"][sb, SAPLING])

    def stats(sel_eps):
        lives = np.flatnonzero(np.isin(eps, sel_eps))
        out = {"lives": len(lives), "mean_life_steps": float(T[lives].mean())}
        for name, ev in events.items():
            cnt, first2, gaps = [], [], []
            for e in lives:
                t = np.flatnonzero(ev[t_off[e]:t_off[e] + T[e]])
                cnt.append(len(t))
                if len(t) >= 2:
                    first2.append(t[1] - t[0]); gaps.extend(np.diff(t))
            cnt, first2, gaps = map(np.asarray, (cnt, first2, gaps))
            q = lambda x: None if not len(x) else {"median": float(np.median(x)), "p90": float(np.percentile(x, 90)),
                                                   "over_64": float((x > 64).mean()), "over_256": float((x > 256).mean())}
            row = {"lives_with_1": float((cnt >= 1).mean()), "lives_with_2": float((cnt >= 2).mean()),
                   "per_life_mean": float(cnt.mean()), "first_to_second": q(first2), "consecutive": q(gaps)}
            if name in reveal:
                idx = np.concatenate([np.flatnonzero(ev[t_off[e]:t_off[e] + T[e]]) + t_off[e] for e in lives])
                row["amount_visible"] = float(reveal[name][idx].mean()) if len(idx) else None
            out[name] = row
        # a ripe plant eaten where this life planted it: delay from planting
        delays, matched, eats = [], 0, 0
        for e in lives:
            r = slice(t_off[e], t_off[e] + T[e])
            plants = [(tuple(face_world[j]), j) for j in np.flatnonzero(placed[r]) + t_off[e]]
            for j in np.flatnonzero(events["plant_eaten"][r]) + t_off[e]:
                eats += 1
                prior = [k for c, k in plants if c == tuple(face_world[j]) and k < j]
                if prior:
                    matched += 1; delays.append(j - max(prior))
        delays = np.asarray(delays)
        out["plant_planted_to_eaten"] = {"eats": eats, "planted_this_life": matched,
                                         "delay_median": float(np.median(delays)) if len(delays) else None,
                                         "delay_min": int(delays.min()) if len(delays) else None}
        return out

    res = {"all": stats([0.1, 0.25, 0.5, 1.0])}
    for e in (0.1, 0.25, 0.5, 1.0):
        res[f"eps_{e}"] = stats([e])
    (HERE / "run").mkdir(exist_ok=True)
    (HERE / "run/recurrence.json").write_text(json.dumps(res, indent=1))
    for k, v in res.items():
        print(f"== {k}: lives {v['lives']}, mean life {v['mean_life_steps']:.0f} steps")
        for name in events:
            r = v[name]; f = r["first_to_second"] or {}
            print(f"  {name:16s} >=1 {r['lives_with_1']:.2f} >=2 {r['lives_with_2']:.2f} per-life {r['per_life_mean']:6.1f} "
                  f"1st->2nd median {f.get('median', float('nan')):6.0f} >64 {f.get('over_64', float('nan')):.2f} "
                  f">256 {f.get('over_256', float('nan')):.2f}" + (f" visible {r['amount_visible']:.2f}" if r.get('amount_visible') is not None else ""))
        print("  plant:", v["plant_planted_to_eaten"])


if __name__ == "__main__":
    main()
