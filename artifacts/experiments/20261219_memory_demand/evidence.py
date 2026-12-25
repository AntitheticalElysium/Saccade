"""Does the world use a law it has seen? Conflicting resource events on the fresh worlds, split by where the evidence for
the yield is: earlier in the same life (by age), only in an earlier life, or nowhere yet. The predicted counter after the
interaction is scored with Phase 3's harness (evaluate.frames, trained world reader, 4 paired draws), from AP1's
beliefs and from Phase 3's fine-tuned beliefs (read on).

    PYTHONPATH=. python artifacts/experiments/20261219_memory_demand/evidence.py [--canonical] [worlds...]
    python artifacts/experiments/20261219_memory_demand/evidence.py summary [--canonical]

--canonical: the context frames get AP1's code for the 7/8 signal (step index 3, saccade/train.py) instead of the
Phase 2 harness's step index 2 (Codex, 20261219_phase4/CONDITIONING.md; same patch as its canonical.py).
"""

import functools
import json
import sys
from pathlib import Path
import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CFG = yaml.safe_load((HERE / "config.yaml").read_text())["evidence"]
DATA = Path.home() / ".cache/saccade_runs/20261218_request_context/data"
LABELS = ROOT / "artifacts/experiments/20261218_request_audit/run"
LAW = {"drink": "water_drink", "cow": "cow_food", "plant": "plant_food"}
OUT = HERE / "run"
TAG = "canonical" if "--canonical" in sys.argv else "evidence"


@functools.lru_cache(maxsize=None)
def cases(g):
    """Every nonterminal drink / cow / plant event of batch g, with the yield's evidence before it. An event identifies
    the yield when its visible increment equals the yield below the cap."""
    lab = np.load(LABELS / f"logged{g}.npz")
    meta = np.load(DATA / f"meta{g}.npz")
    rules = json.loads((DATA / f"batch{g}.json").read_text())["rules"]
    out = []
    for lane in range(24):
        life, first = meta["life"][lane], meta["first"][lane]
        start = np.maximum.accumulate(np.where(first, np.arange(len(first)), 0))
        for typ in LAW:
            S = CFG["standard"][typ]
            Y = rules[lane].get(LAW[typ], S)
            field, delta = ("raw", "d") if typ == "drink" else ("food", "f")
            seen = []
            for i in np.flatnonzero(lab[typ][lane] > 0):
                if lab["dead"][lane, i]:
                    continue
                t, b = int(lab["time"][lane, i]), int(lab[field][lane, i])
                same = [s for s, l in seen if l == life[t]]
                other = [s for s, l in seen if l != life[t]]
                after, std = min(CFG["cap"], b + Y), min(CFG["cap"], b + S)
                out.append(dict(world=24 * g + lane, t=t, typ=typ, before=b, after=after, std=std,
                                conflict=after != std, cat="same" if same else "earlier" if other else "none",
                                gap=t - same[-1] if same else -1, slot=65 if typ == "drink" else 64,
                                ctx=bool(t + 1 - CFG["min_context"] >= start[t + 1])))
                if int(lab[delta][lane, i]) == Y and b + Y <= CFG["cap"]:
                    seen.append((t, life[t]))
    return out


def chosen(w):
    g = w // 24
    cs = [c for c in cases(g) if c["world"] == w and c["ctx"]]
    ref = [c for c in cs if not c["conflict"]][:: CFG["reference_every"]]
    return [c for c in cs if c["conflict"]] + ref


def run(worlds):
    sys.path.insert(0, str(ROOT / "artifacts/experiments/20261218_memory_in_belief"))
    import evaluate as E
    from evaluate import MM, R, S, torch
    if TAG == "canonical":
        code = E.M.shortcut_code
        E.M.shortcut_code = lambda s, e, k: code(s, 3 if (s, e, k) == (7, 2, 8) else e, k)
        assert E.M.shortcut_code(7, 2, 8) == 34 and E.M.shortcut_code(6, 2, 8) == 24
    m, head, old, original, tuned, _ = E.models(str(ROOT / CFG["checkpoint"]))
    read = S.load_reader(S.READER, S.CK, E.DEV)
    dec = E.decoders()
    arms = {"world_ap1": ("world", "ap1"), "world_on": ("world", "on")}
    weights = {"ap1": original, "on": tuned}
    OUT.mkdir(exist_ok=True)
    for w in worlds:
        dst = OUT / f"{TAG}_{w}.npz"
        cs = chosen(w)
        if dst.exists() or not cs:
            continue
        with torch.no_grad():
            x = R.data(w)
            R.device(x)
            x.model = m
            exp = MM.Experience(x, x.z)
            m.belief.load_state_dict(original, strict=False)
            bps = {"ap1": E.beliefs(m, x, exp, read=False)[0]}
            m.belief.load_state_dict(tuned)
            bps["on"] = E.beliefs(m, x, exp)[0]
            rows = [("cross", c["t"] + 1, -1, -1, -1) for c in cs]
            n = CFG["rows_per_call"]
            tok = np.concatenate([E.frames(m, read, x, rows[a:a + n], arms, bps, {"world": head}, weights, keep_p=True)[0]["counter"]
                                  for a in range(0, len(rows), n)], 2)          # [draws, arms, cases, 2, 16]
        slot = np.array([c["slot"] for c in cs])
        pred = np.zeros(tok.shape[:3], int)
        for sl in (64, 65):
            tree, digit = dec[sl]
            sel = slot == sl
            pred[:, :, sel] = digit[tree.query(tok[:, :, sel, sl - 64].reshape(-1, 16).astype(float))[1]].reshape(pred[:, :, sel].shape)
        truth = x.p[[c["t"] + 1 for c in cs]][:, 64:66].float().cpu().numpy()
        true_digit = np.array([dec[c["slot"]][1][dec[c["slot"]][0].query(truth[i, c["slot"] - 64].astype(float))[1]] for i, c in enumerate(cs)])
        np.savez_compressed(dst, pred=pred, arms=np.array(list(arms)), true_digit=true_digit,
                            **{k: np.array([c[k] for c in cs]) for k in cs[0]})
        print(w, len(cs), flush=True)


def summary():
    z = [dict(np.load(f)) for f in sorted(OUT.glob(f"{TAG}_[0-9]*.npz"))]
    c = {k: np.concatenate([f[k] for f in z], axis=2 if k == "pred" else 0) for k in z[0] if k != "arms"}
    arms = list(z[0]["arms"])
    gap = c["gap"]
    lo, hi = CFG["gap_bins"]
    groups = {"same_le8": (c["cat"] == "same") & (gap <= lo), "same_9_64": (c["cat"] == "same") & (gap > lo) & (gap <= hi),
              "same_gt64": (c["cat"] == "same") & (gap > hi), "earlier_life_only": c["cat"] == "earlier", "none": c["cat"] == "none"}
    res = {"decoder_on_truth": float((c["true_digit"] == c["after"]).mean()), "worlds": len(z), "by_type": {}}
    for typ in LAW:
        res["by_type"][typ] = {}
        for name, gm in list(groups.items()) + [("reference_standard_compatible", None)]:
            m = (c["typ"] == typ) & (c["conflict"] if gm is not None else ~c["conflict"]) & (gm if gm is not None else True)
            if not m.any():
                continue
            row = {"cases": int(m.sum()), "worlds": int(len(np.unique(c["world"][m])))}
            for i, a in enumerate(arms):
                p = c["pred"][:, i, m]
                row[a] = {"correct": float((p == c["after"][m]).mean()), "standard_rule": float((p == c["std"][m]).mean()),
                          "unchanged": float((p == c["before"][m]).mean())}
            res["by_type"][typ][name] = row
    (HERE / f"{TAG}.json").write_text(json.dumps(res, indent=1) + "\n")
    return res


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--canonical"]
    if args == ["summary"]:
        print(json.dumps(summary(), indent=1))
    else:
        run([int(a) for a in args] or list(range(CFG["worlds"][0], CFG["worlds"][1] + 1)))
