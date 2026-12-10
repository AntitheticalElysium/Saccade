"""Independent semantic/coverage and negative-control checks. No model updates."""
import importlib
import json
from pathlib import Path

import numpy as np
import torch

E = importlib.import_module("artifacts.experiments.20261030_fovea_placement.evaluate")
PM, D = E.PM, E.D
OUT = Path(__file__).resolve().parent
ROOT = E.ROOT
torch.set_num_threads(6)
res = {}


def save():
    (OUT / "semantic_checks.json").write_text(json.dumps(res, indent=2) + "\n")


L = dict(np.load(ROOT / "artifacts/eda/s0/s0_dev_labels.npz"))
enc = torch.load(ROOT / "artifacts/experiments/20261028_saccade_p1_dissection/real_dev.pt", mmap=True, weights_only=False)
s_off, a_off = PM.offsets(L)
rows = E.FC.contexts(L, enc, np.random.default_rng(2029))["random"][:1000]
gs = np.array([s_off[r[0]] + r[1] - 1 for r in rows])
act = np.array([L["t_action"][a_off[r[0]] + r[1] - 1] for r in rows])
direc = E.FC.DIRS[L["s_dir"][gs]]
face = L["s_view"][gs, 3 + direc[:, 0], 4 + direc[:, 1]]
attempt = (act == 5) & (face == 3) & ~L["s_sleep"][gs]
before = L["s_body"][gs, 2]
after = L["s_body"][gs + 1, 2]
failed = attempt & (after == before)
unchanged = before == after
res["failed_drink_control"] = {
    "random_rows": len(rows), "drink_attempts": int(attempt.sum()), "failed_drink_attempts": int(failed.sum()),
    "hallucination_denominator": int(unchanged.sum()),
    "false_change_increase_if_every_failed_drink_is_wrong": float(failed.sum() / unchanged.sum()),
    "would_pass_point_estimate_0_01_bound": bool(failed.sum() / unchanged.sum() <= .01)}

# Full-data supported vs failed attempts (all starting resource values).
act_all = np.concatenate([np.r_[L["t_action"][a_off[e]:a_off[e+1]], -1] for e in range(len(L["ep_T"]))])
dd = E.FC.DIRS[L["s_dir"]]
face_all = L["s_view"][np.arange(len(dd)), 3+dd[:,0], 4+dd[:,1]]
end_state = np.zeros(len(dd), bool); end_state[s_off[1:]-1] = True
is_drink_attempt = (act_all == 5) & (face_all == 3) & ~L["s_sleep"] & ~end_state
vals = L["s_body"][:,2]
res["all_dev_drink_attempts"] = {"attempts": int(is_drink_attempt.sum()),
    "unchanged": int((is_drink_attempt & (np.roll(vals,-1) == vals)).sum())}

# The glimpse instrument gate promised in PLAN.md is not applied by summarise.
o = {"row_ctx": np.array([0]), "f_real": np.array([1.]), "f_gen": np.array([0.]),
     "f_den": np.zeros((1,len(E.FC.SIGMAS))), "valid": np.ones(1,bool)}
ro = {"eye_elsewhere": np.array([False]), "covered": np.array([True]),
      "glimpse_f_gen": np.array([0.]), "glimpse_f_real": np.array([0.])}
s = E.summarise(o, [(0,1)], [(65,"drink",0,1,True)], ro)
res["invalid_glimpse_projection"] = {"recorded_event_rate": 1., "real_projection": 0.,
                                     "nevertheless_reported": "glimpse_projection" in s}
save()
del L, enc

# Audit actual class coverage separately, without counting another simultaneous target as a hit.
L = dict(np.load(PM.LABELS))
cfg = E.TR.load_cfg()
split = D.load_split(cfg)
s_off, _ = PM.offsets(L)
where = {(int(s),int(o)): e for e,(s,o) in enumerate(zip(L["ep_shard"],L["ep_slot"]))}
order = [where[(ep.shard,ep.slot)] for ep in split["train"]]
g = np.concatenate([np.arange(s_off[e]+1,s_off[e+1]) for e in order])
ctx = PM.context_ids(L)[g-1]
tgt, cls = PM.target_cells(L)
doc = json.loads((PM.HERE / "map.json").read_text())
rule = {int(k): tuple(v) for k,v in doc["rule"].items()}
attempt = np.isin(ctx,list(rule))
w = np.array([rule.get(int(c),(-1,-1)) for c in ctx])
widx = np.where(w[:,0]>=0,(w[:,0]-1)*7+w[:,1]-1,0)
res["coverage_by_actual_target_cell"] = {}
for name in PM.TARGETS:
    bit = cls[g] == PM.LA.CLASSES.index(name)
    m = bit.any(1)
    prior = ((bit[m].astype(np.int32) @ PM.COVER.T.astype(np.int32)) > 0).mean(1)
    guided_hit = (bit[m] & PM.COVER[widx[m]]).any(1) & attempt[m]
    guided = np.where(attempt[m], PM.Q*guided_hit+(1-PM.Q)*prior,prior)
    res["coverage_by_actual_target_cell"][name] = {
        "frames":int(m.sum()), "reported_prior":doc["predicted_coverage"][name]["covered_prior"],
        "actual_prior":float(prior.mean()), "reported_guided":doc["predicted_coverage"][name]["covered_guided"],
        "actual_guided":float(guided.mean())}
save()
print(json.dumps(res, indent=2), flush=True)
