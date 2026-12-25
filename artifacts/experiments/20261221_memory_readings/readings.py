"""Readings of existing results only (no training): where Codex's associative-memory gain comes from, and what the
Phase 3 encounter reader's value projection learned. Run from the repo root: .venv/bin/python <this file>"""

import json
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
R = Path("artifacts/experiments/20261221_ap1_decision/run")
DATA = {"dev": (Path.home() / ".cache/saccade_runs/20261220_law_demand/data", range(37, 41)),
        "alt": (Path.home() / ".cache/saccade_runs/20261218_request_context/data", range(9, 13))}
SEEDS = [53782, 53783, 53784]
OBS = 81 * 16 + 9 * 64 + 49 + 8                                     # Phase 3 evidence layout (memory_model.py)


def meta(root, groups):
    eps, varied, life, rew, done = [], [], [], [], []
    for g in groups:
        b = json.load(open(root / f"batch{g}.json"))
        m = np.load(root / f"meta{g}.npz")
        ok = m["valid"] & ~m["first"]
        assert (ok.sum(1) == 5000).all()
        eps += [round(e, 2) for e in b["eps"]]
        varied += [bool(r) for r in b["rules"]]
        for k, lst in (("life", life), ("reward", rew), ("done", done)):
            lst.append(m[k][ok].reshape(24, 5000))
    return np.array(eps), np.array(varied), *map(np.concatenate, (life, rew, done))


def memory_gain():
    out = {}
    for label, (root, groups) in DATA.items():
        eps, varied, life, rew, done = meta(root, groups)
        S = {a: np.stack([np.load(R / f"output_{a}_{s}.npz")[f"{label}_intact"] for s in SEEDS]).mean(0)
             for a in ("all", "none", "pooled")}                     # log scores [world, t, (reward, cont)], higher = better
        later = life > life.min(1, keepdims=True)
        n = rew.size
        res = {"joint_loss": {a: float(-S[a].sum(-1).mean()) for a in S}, "by_player": [], "by_event": {}}
        for v in (False, True):
            for e in sorted(set(eps)):
                w = (eps == e) & (varied == v)
                gp, ga = [(S[a] - S["none"]).sum(-1)[w] for a in ("pooled", "all")]
                res["by_player"].append(dict(varied=v, eps=e, worlds=int(w.sum()), pooled=float(gp.mean()),
                                             addressed=float(ga.mean()), addressed_first_life=float(ga[~later[w]].mean()),
                                             addressed_later_lives=float(ga[later[w]].mean()),
                                             deaths_per_world=float(done[w].sum(1).mean())))
        classes = {"death": done, "damage": (rew < -0.01) & ~done, "achievement": (rew >= 0.5) & ~done,
                   "health_gain": (rew > 0.01) & (rew < 0.5) & ~done, "quiet": (np.abs(rew) <= 0.01) & ~done}
        for k, msk in classes.items():
            d, p = [(S[a] - S["none"])[msk] for a in ("all", "pooled")]
            res["by_event"][k] = dict(share=float(msk.mean()), addressed_reward=float(d[:, 0].sum() / n),
                                      addressed_cont=float(d[:, 1].sum() / n), pooled_reward=float(p[:, 0].sum() / n),
                                      pooled_cont=float(p[:, 1].sum() / n))
        tot = (S["all"] - S["none"]).sum(-1).mean(1)
        res["corr_world_gain_deaths"] = float(np.corrcoef(tot, done.sum(1))[0, 1])
        out[label] = res
    return out


def phase3_value_projection():
    out = {}
    for k in (600, 1800):
        st = torch.load(f"artifacts/experiments/20261218_memory_in_belief/run/final_{k}.pt", map_location="cpu",
                        weights_only=False)["belief"]
        V = st["read.v.weight"].float()
        col = V.norm(dim=0)
        rew, done = col[2 * OBS + 17], col[2 * OBS + 18]
        out[k] = dict(obs_mean=float(col[: 2 * OBS].mean()), obs_max=float(col[: 2 * OBS].max()),
                      reward=float(rew), done=float(done), reward_rank=int((col > rew).sum()),
                      done_rank=int((col > done).sum()), columns=col.numel(),
                      init_scale=float((V.shape[0] / 3) ** 0.5 / V.shape[1] ** 0.5))
    return out


if __name__ == "__main__":
    res = {"memory_gain": memory_gain(), "phase3_value_projection": phase3_value_projection()}
    (HERE / "readings.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res["phase3_value_projection"], indent=1))
    for label, r in res["memory_gain"].items():
        print(label, r["joint_loss"], {k: round(v["addressed_reward"] + v["addressed_cont"], 5) for k, v in r["by_event"].items()})
