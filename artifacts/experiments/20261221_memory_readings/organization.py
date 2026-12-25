"""How did the trained associative read organise memory? Reading of Codex's fitted mid-stack reads (20261221_shared_memory,
seed 53782) on the 96 DEV worlds. No training. Key = softmax over 8 learned channels of the action-token state after
mixer 3 (the memory's 'nodes'); per world, each channel accumulates the outcomes that followed (its 'edges')."""

import json
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
RUN = Path("artifacts/experiments/20261221_shared_memory/run")
DATA = Path.home() / ".cache/saccade_runs/20261220_law_demand/data"
ACTIONS = ["noop", "left", "right", "up", "down", "do", "sleep", "place_stone", "place_table", "place_furnace",
           "place_plant", "make_wood_pickaxe", "make_stone_pickaxe", "make_iron_pickaxe", "make_wood_sword",
           "make_stone_sword", "make_iron_sword"]


def labels():
    out = {k: [] for k in ("sleep", "light", "act", "reward", "done", "life", "eps", "varied", "world")}
    for g in range(37, 41):
        m = np.load(DATA / f"meta{g}.npz")
        b = json.load(open(DATA / f"batch{g}.json"))
        ok = m["valid"] & ~m["first"]
        a, t = np.where(ok)
        sh = lambda x: x.reshape(24, 5000)
        out["sleep"].append(sh(m["sleeping"][a, t - 1]))
        out["light"].append(sh(m["light"][a, t - 1]))
        out["act"].append(sh(m["act"][a, t - 1]))
        out["reward"].append(sh(m["reward"][a, t]))
        out["done"].append(sh(m["done"][a, t]))
        out["life"].append(sh(m["life"][a, t]))
        out["eps"].append(np.repeat(np.array(b["eps"])[:, None], 5000, 1))
        out["varied"].append(np.repeat(np.array([bool(r) for r in b["rules"]])[:, None], 5000, 1))
        out["world"].append(np.repeat(np.arange(24)[:, None] + 24 * (g - 37), 5000, 1))
    return {k: np.concatenate(v) for k, v in out.items()}


def keys(tag):
    sd = torch.load(RUN / f"{tag}_53782.pt", map_location="cpu")
    parts = []
    for g in range(37, 41):                                      # features{g}: [lane, step, (percept, action, h0, sensor), 256]
        m = np.load(DATA / f"meta{g}.npz")
        a, t = np.where(m["valid"] & ~m["first"])
        parts.append(np.load(RUN / f"features{g}.npy", mmap_mode="r")[a, t - 1, 1].reshape(24, 5000, 256))
    x = torch.from_numpy(np.concatenate(parts)).float()
    x = torch.nn.functional.layer_norm(x, (256,), sd["n.weight"], sd["n.bias"])
    return torch.softmax(x @ sd["key.weight"].T + sd["key.bias"], -1).numpy()       # [96, 5000, 8]


def describe(tag, L):
    k = keys(tag)
    top = k.argmax(-1)
    dmg = (L["reward"] < -0.01) & ~L["done"]
    ach = (L["reward"] >= 0.5) & ~L["done"]
    res = {"mean_max_weight": float(k.max(-1).mean()),
           "effective_channels": float(np.exp(-(k.mean((0, 1)) * np.log(k.mean((0, 1)) + 1e-12)).sum())),
           "channels": []}
    for c in range(8):
        s = top == c
        if s.sum() < 50:
            res["channels"].append(dict(channel=c, share=float(s.mean())))
            continue
        acts = np.bincount(L["act"][s].clip(0, 16), minlength=17) / s.sum()
        per_world = [dmg[w][s[w]].mean() for w in range(96) if s[w].sum() >= 30]
        res["channels"].append(dict(
            channel=c, share=float(s.mean()), asleep=float(L["sleep"][s].mean()), light=float(L["light"][s].mean()),
            next_damage=float(dmg[s].mean()), next_achievement=float(ach[s].mean()), next_death=float(L["done"][s].mean()),
            random_player=float((L["eps"][s] >= 0.99).mean()), top_actions={ACTIONS[i]: round(float(acts[i]), 3) for i in np.argsort(-acts)[:3]},
            damage_rate_across_worlds=[float(np.percentile(per_world, q)) for q in (10, 50, 90)] if per_world else None))
    return res


if __name__ == "__main__":
    L = labels()
    base = dict(asleep=float(L["sleep"].mean()), light=float(L["light"].mean()),
                next_damage=float(((L["reward"] < -0.01) & ~L["done"]).mean()),
                next_achievement=float(((L["reward"] >= 0.5) & ~L["done"]).mean()), next_death=float(L["done"].mean()))
    res = {"all_steps": base, **{tag: describe(tag, L) for tag in ("fact", "percept")}}
    (HERE / "organization.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))
