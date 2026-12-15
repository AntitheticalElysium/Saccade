"""CPU replay of saved native draws and actual P1 training frame/gaze traces.

Run from the repository root with the project Python. No model fitting.
"""
import importlib
import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

from craftax.craftax_classic.constants import Achievement, Action
from saccade import chooser as C, data as D, train as TR

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
RUNS = {
    "f4": "20261106_p1f4", "hud": "20261109_p1_hud_change", "f5": "20261111_p1f5",
    "f6": "20261113_p1f6", "f61": "20261114_p1f61", "p15": "20261116_p15",
}
WORLDS = tuple(RUNS)
CV = importlib.import_module("artifacts.experiments.20261106_determinant_curves.curves")
CR = importlib.import_module("artifacts.experiments.20261106_decision_levels.crafting")
CLASSES = {"wood": "COLLECT_WOOD", "stone": "COLLECT_STONE", "coal": "COLLECT_COAL", "iron": "COLLECT_IRON"}
IRON_PICKAXE = Action.MAKE_IRON_PICKAXE.value


def packed_mask(events, targets, wins, covers, hud, face):
    mask = events[targets]
    on_hud = covers[wins, hud]
    on_face = covers[wins, face[targets]]
    return np.array([mask.sum(), (mask & on_hud).sum(), (mask & on_face).sum(), (mask & on_hud & on_face).sum()])


def train_exposure():
    checkpoints = {
        w: torch.load(EXP / sub / "run/ckpt_10.pt", map_location="cpu", mmap=True, weights_only=False)
        for w, sub in RUNS.items()
    }
    first = checkpoints["p15"]
    assert all(ck["state"]["frames"] == first["state"]["frames"] for ck in checkpoints.values())
    assert all(ck["cfg"]["data"] == first["cfg"]["data"] for ck in checkpoints.values())
    assert all(ck["provenance"]["manifest_sha256"] == first["provenance"]["manifest_sha256"] for ck in checkpoints.values())
    assert first["provenance"]["manifest_sha256"] == TR.file_sha256(D.RP.STORE / "manifest.json")
    eps = D.load_split(first["cfg"])["train"]
    with np.load(CV.LABELS / "s0_train_labels.npz") as f:
        span = np.r_[0, np.cumsum(f["ep_T"] + 1)]
        lookup = {(int(sh), int(sl)): e for e, (sh, sl) in enumerate(zip(f["ep_shard"], f["ep_slot"]))}
        select = [lookup[e.shard, e.slot] for e in eps]
        assert all(e.T == f["ep_T"][i] for e, i in zip(eps, select))
        idx = np.concatenate([np.arange(span[i], span[i + 1]) for i in select])
        source = {k: f[k][idx] for k in ("s_inv", "s_view", "s_dir", "s_sleep", "s_ach")}
        a_span = np.r_[0, np.cumsum(f["ep_T"])]
        a = f["t_action"]
        action = np.concatenate([np.r_[-1, a[a_span[i]:a_span[i + 1]]] for i in select])
    nframe = len(action)
    prev = np.arange(nframe) - 1
    prev[0] = 0
    direction = CV.IF.DIRS[source["s_dir"][prev]]
    rr, cc = 3 + direction[:, 0], 4 + direction[:, 1]
    face = rr * 9 + cc
    terrain = source["s_view"][prev, rr, cc]
    awake = ~source["s_sleep"][prev]
    by_class = {}
    # target index is post-action frame. Episode starts have no target in the trace.
    for kind, (block, _, hud, tool) in CV.MINING.items():
        col = CV.HUD[hud][1]
        before, after = source["s_inv"][prev, col], source["s_inv"][:, col]
        at = (action == CV.DO) & awake & (terrain == block)
        if tool is not None:
            at &= source["s_inv"][prev, tool] >= 1
        for n in range(9):
            by_class[f"{kind}_{n}"] = (at & (before == n) & (after == n + 1), hud)
        col_ach = Achievement[CLASSES[kind]].value
        by_class[f"{kind}_first_unlock"] = (
            at & ~source["s_ach"][prev, col_ach] & source["s_ach"][:, col_ach], hud)
    col, hud, ach = CR.TOOLS[IRON_PICKAXE]
    by_class["iron_pickaxe_first_unlock"] = (
        (action == IRON_PICKAXE) & ~source["s_ach"][prev, ach] & source["s_ach"][:, ach], hud)
    trace = {w: np.memmap(EXP / sub / "run/gaze.bin", dtype=C.TRACE, mode="r") for w, sub in RUNS.items()}
    nrows = len(trace["p15"])
    assert nrows == first["state"]["frames"] == len(trace["f4"])
    assert all(nrows == len(t) == checkpoints[w]["fixation_controller"]["trace_rows"] for w, t in trace.items())
    exact = {w: {key: 0 for key in ("target", "episode", "uniform", "window")} for w in RUNS}
    covers = np.zeros((len(C.WIN), 81), bool)
    covers[np.arange(len(C.WIN))[:, None], C.WIN.numpy()] = True
    histogram = {w: np.zeros(nframe, dtype=np.int32) for w in RUNS}
    gaze_worlds = ("f4", "f61", "p15")
    exposure = {k: {w: np.zeros(4, dtype=np.int64) for w in gaze_worlds} for k in by_class}
    for start in range(0, nrows, 500_000):
        batch = {w: t[start:start + 500_000] for w, t in trace.items()}
        baseline = batch["p15"]
        active = baseline["target"] >= 0
        targets = baseline["target"][active]
        windows = {w: batch[w]["window"][active] for w in gaze_worlds}
        for w,t in batch.items():
            for key in exact[w]:
                exact[w][key] += int(np.count_nonzero(t[key] != baseline[key]))
            # Retain a separate count check even if stream order is different.
            y=t["target"][t["target"] >= 0]
            histogram[w] += np.bincount(y, minlength=nframe).astype(np.int32)
        if all(exact[w]["target"] == 0 for w in gaze_worlds):
            for k, (event, hud) in by_class.items():
                for w,win in windows.items():
                    exposure[k][w] += packed_mask(event, targets, win, covers, hud, face)
    assert all(exact[w]["target"] == 0 for w in gaze_worlds), exact
    result = {}
    for k, (m, _) in by_class.items():
        result[k] = {"unique": int(m.sum()), "exposures": {w: int(h[m].sum()) for w,h in histogram.items()},
                     "gaze": {w: {"seen": int(v[0]), "hud": int(v[1]), "faced": int(v[2]), "both": int(v[3])}
                              for w,v in exposure[k].items()}}
        assert all(v["seen"] == result[k]["exposures"][w] for w,v in result[k]["gaze"].items())
    return {"manifest_sha256": first["provenance"]["manifest_sha256"], "frames": nrows, "train_episodes": len(eps),
            "relative_to_p15_trace_differing_rows": exact, "exposure": result}


def mean(x, m=None):
    x = x if m is None else x[m]
    return float(np.mean(x)) if len(x) else None


def deltas(arrays, ep):
    """Paired difference, bootstrapped by parent episode across a matched cohort."""
    _, group = np.unique(ep, return_inverse=True)
    count = np.bincount(group)
    draw = np.random.default_rng(61119).integers(len(count), size=(3000, len(count)))
    out = {}
    for label, delta in (("p15-f61", arrays["p15"] - arrays["f61"]), ("p15-f4", arrays["p15"] - arrays["f4"])):
        numerator = np.bincount(group, weights=delta)
        out[label] = {"delta": mean(delta), "ci95": np.quantile(numerator[draw].sum(1) / count[draw].sum(1), [.025,.975]).tolist()}
    return out


def load_panel(panel, prefix=""):
    raw = {}
    for w in WORLDS:
        p = EXP / RUNS[w] / "readings/consequences" / panel / "raw.npz"
        with np.load(p) as d:
            raw[w] = {k.removeprefix(prefix): d[k] for k in d.files if k.startswith(prefix)}
    for w in WORLDS:
        for key in ("j", "stratum", "rec_event"):
            assert np.array_equal(raw[w][key], raw["p15"][key]), (panel,w,key)
    return raw


def panel_readings(raw, T, masks, measure):
    j = raw["p15"]["j"]
    result = {}
    for key, m in masks.items():
        if not m.any():
            continue
        ws = {w: measure(raw[w], m, j[m]) for w in WORLDS}
        result[key] = {"histories": int(len(np.unique(j[m]))), "episodes": int(len(np.unique(T["ep"][j[m]]))),
                       "futures": int(m.sum()), "arms": {}}
        for w, (metrics, succes) in ws.items():
            result[key]["arms"][w] = metrics
        result[key]["paired_success"] = deltas({w: ws[w][1].astype(float) for w in WORLDS}, T["ep"][j[m]])
    return result


def eval_readings(train):
    L = dict(np.load(CV.LABELS / "s0_dev_labels.npz"))
    T = CV.transitions(L)
    raw = load_panel("curves", "mining/")
    strata = raw["p15"]["stratum"]
    j = raw["p15"]["j"]
    item = np.array([x.split("_")[0] for x in strata])
    counts = np.array([int(x.split("_")[1]) for x in strata])
    cols = np.array([CV.HUD[CV.MINING[k][2]][1] for k in item])
    expected = T["true_inv"][j, cols] == counts + 1
    prior_age = np.zeros_like(L["s_inv"], dtype=np.int32)
    off = np.r_[0, np.cumsum(L["ep_T"] + 1)]
    for a,b in zip(off[:-1],off[1:]):
        i = np.arange(b-a)[:,None]
        changed = np.concatenate([np.ones((1, L["s_inv"].shape[1]), bool), L["s_inv"][a+1:b]!=L["s_inv"][a:b-1]])
        prior_age[a:b] = i - np.maximum.accumulate(np.where(changed, i, 0), axis=0)
    ages = prior_age[T["g"][j], cols]
    masks = {}
    for key in np.unique(strata):
        masks[key] = (strata == key) & expected
    for k in CV.MINING:
        masks[f"{k}_first_unlock"] = (item==k) & expected & raw["p15"]["rec_event"]

    def mine(o, m, jj):
        k = item[m][0]
        _, left, hud, _ = CV.MINING[k]
        digit = o[f"gen_hud{hud}"][m]
        rec = o[f"rec_hud{hud}"][m]
        n = counts[m]
        correct, copy = digit==n+1, digit==n
        clear = (o["gen_kind"][m]==0) & (o["gen_terr"][m]==left)
        reward = o["gen_unlock_p"][m]
        age_bins = {}
        for a,b in ((0,8),(8,32),(32,96),(96,10000)):
            am=(ages[m]>=a)&(ages[m]<b)
            age_bins[f"{a}-{b-1}"] = {"histories": int(len(np.unique(jj[am]))), "digit":mean(correct, am)}
        return {"digit":mean(correct), "copy":mean(copy), "wrong_other":mean(~(correct|copy)), "clear":mean(clear),
                "clear_without_increment":mean(clear & ~correct), "digit_given_clear":mean(correct, clear),
                "clean_real_reader":mean(rec==n+1), "mean_digit_confidence_on_copy":mean(o[f"gen_hud{hud}_p"][m], copy),
                "head_generated":mean(reward), "head_real":mean(o["rec_head_unlock_p"][m]),
                "head_gen_if_digit_correct":mean(reward,correct), "head_gen_if_digit_wrong":mean(reward,~correct),
                "age":age_bins}, correct

    mining = panel_readings(raw, T, masks, mine)
    associations = {}
    selected = [k for k,v in mining.items() if k in train["exposure"] and "_" in k
                and k.split("_")[1].isdigit() and v["histories"] >= 25]
    for tag, ks in [("pooled",selected), *((i,[k for k in selected if k.startswith(i+"_")]) for i in CV.MINING)]:
        if len(ks) >= 3:
            frequency = [train["exposure"][k]["unique"] for k in ks]
            association = lambda values: float(spearmanr(frequency, values).statistic)
            associations[tag] = {"cells":len(ks), **{w:association([mining[k]["arms"][w]["digit"] for k in ks]) for w in WORLDS},
                                 "p15-f61":association([mining[k]["paired_success"]["p15-f61"]["delta"] for k in ks]),
                                 "p15-f4":association([mining[k]["paired_success"]["p15-f4"]["delta"] for k in ks])}

    raw = load_panel("crafting")
    j=raw["p15"]["j"]
    strata=raw["p15"]["stratum"]
    mask=(strata==f"{IRON_PICKAXE}_made0") & raw["p15"]["rec_event"]

    def craft(o,m,jj):
        col, hud, _ = CR.TOOLS[IRON_PICKAXE]
        base = T["inv"][jj,col]
        digit = o[f"gen_hud{hud}"][m]
        expected = digit==base+1
        correct_spending = {f"spent_{k}":o[f"gen_hud{CR.MAT[i]}"][m]==T["inv"][jj,i]-1
                            for i,k in enumerate(("wood","stone","coal","iron"))}
        coherent = expected & np.all(list(correct_spending.values()),axis=0)
        reward=o["gen_unlock_p"][m]
        return {"digit":mean(expected), "copied_digit":mean(digit==base),
                "clean_real_reader":mean(o[f"rec_hud{hud}"][m]==base+1),
                "head_generated":mean(reward), "head_real":mean(o["rec_head_unlock_p"][m]),
                "head_gen_if_digit_correct":mean(reward,expected), "head_gen_if_digit_wrong":mean(reward,~expected),
                "coherent":mean(coherent), **{k:mean(v) for k,v in correct_spending.items()}}, expected

    return {"mining":mining, "correlations_exposure":associations,
            "crafting":panel_readings(raw,T,{"iron_pickaxe_first_unlock":mask},craft)}


if __name__ == "__main__":
    exposure = train_exposure()
    print("training exposure checked", flush=True)
    res = {"train":exposure, "native":eval_readings(exposure)}
    (HERE/"RESULTS.json").write_text(json.dumps(res,indent=2,allow_nan=False)+"\n")
    print("native panels checked", flush=True)
