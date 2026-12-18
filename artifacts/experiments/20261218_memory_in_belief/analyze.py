"""Readings for PLAN.md from run/test_*.npz: descriptive 95% intervals from Phase 2's whole-world bootstrap
(analyze.py: group, stat, reduce; 10,000 resamples of the 96 fresh worlds)."""

import json
import sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "20261218_phase2"))
import analyze as A  # noqa: E402

AUDIT = HERE.parent / "20261218_request_audit"
DATA = Path.home() / ".cache/saccade_runs/20261218_request_context/data"
OUT = HERE / "run"
TEST = range(216, 312)


def load():
    files = {w: dict(np.load(OUT / f"test_{w}.npz")) for w in TEST}
    z = {}
    keys = sorted({k for f in files.values() for k in f if k.startswith("p_") and k != "p_arms"})
    z.update({k: np.concatenate([f[k] for f in files.values()]) for k in keys})
    z["p_arms"] = files[216]["p_arms"]
    c = {k[2:]: np.concatenate([f[k] for f in files.values() if k in f], axis=1 if k == "c_counter" else 0)
         for k in sorted({k for f in files.values() for k in f if k.startswith("c_") and k not in ("c_arms", "c_skipped_early")})}
    c["world"] = np.concatenate([np.full(len(f["c_t"]), w) for w, f in files.items() if "c_t" in f])
    c["arms"] = next(f["c_arms"] for f in files.values() if "c_arms" in f)
    skipped = int(sum(int(f.get("c_skipped_early", 0)) for f in files.values()))
    use = {k: float(np.mean([f[k] for f in files.values()])) for k in ("belief_change_rms", "belief_change_vs_ap1_rms")}
    return z, c, skipped, use


def decoders():
    """Codex's nearest-example readout (request_audit/hud.py): every fifth pre-action reading of fit worlds 0-95."""
    out = {}
    for slot, field in ((65, "raw"), (64, "food")):
        xs, ys = [], []
        for g in range(4):
            lab = np.load(AUDIT / "run" / f"logged{g}.npz")
            p = np.load(DATA / f"{g}_p.npy", mmap_mode="r")
            tt = lab["time"][:, ::5]
            xs.append(p[np.arange(24)[:, None], tt, slot].reshape(-1, 16))
            ys.append(lab[field][:, ::5].ravel())
        out[slot] = (cKDTree(np.concatenate(xs).astype(float)), np.concatenate(ys))
    return out


def main():
    z, c, skipped, use = load()
    p = A.group(z, "p")
    tag = p["tag"]
    groups = {g: tag == g for g in ("change", "stable", "occluded", "ordinary")}
    groups["sleep_onset"] = np.isin(tag, ["sleep_on", "sleep_anchor"])
    groups["sleep_other"] = np.isin(tag, ["sleep_failed", "sleep_hold", "sleep_wake", "sleep_awake"])
    arms = p["arms"].tolist()
    R = {"n": {g: int(m.sum()) for g, m in groups.items()}, "use": use}
    hard = p["hard"]                                                         # [rows, arms, draws], paired noise
    for cc in ("world_off", "world_shuffled", "world_ap1"):                  # PLAN item 4: predictions that change
        R["use"][f"focus_class_changed_on_vs_{cc[6:]}"] = float((hard[:, arms.index("world_on")] != hard[:, arms.index(cc)]).mean())

    def s(m, a, cc=None, key="correct", den=None):
        return A.stat(p, m, key, a, cc, den)

    def mse(m, a, cc=None):
        return s(m, a, cc, "allmse")

    R["levels"] = {a: {"change": s(groups["change"], a)["value"], "stable": s(groups["stable"], a)["value"],
                       "obstructed": s(groups["occluded"], a)["value"],
                       "ordinary_terrain": s(groups["ordinary"], a, None, "hits_all", "den_all")["value"],
                       "ordinary_mse": float(A.scores(p, "allmse", a)[groups["ordinary"]].mean()),
                       "sleep_onset_mse": float(A.scores(p, "allmse", a)[groups["sleep_onset"]].mean()),
                       "sleep_other_mse": float(A.scores(p, "allmse", a)[groups["sleep_other"]].mean())} for a in arms}
    pairs = [("world_on", "world_off"), ("world_on", "world_shuffled"), ("empty_on", "empty_off"), ("world_on", "world_ap1"), ("world_on", "blend_ap1"),
             ("world_ap1", "phase2_ap1"), ("world_on", "phase2_ap1")]
    R["contrasts"] = {}
    for a, cc in pairs:
        R["contrasts"][f"{a}-{cc}"] = {
            "change": s(groups["change"], a, cc), "stable": s(groups["stable"], a, cc),
            "obstructed": s(groups["occluded"], a, cc),
            "ordinary_terrain": s(groups["ordinary"], a, cc, "hits_all", "den_all"),
            "ordinary_mse": mse(groups["ordinary"], a, cc), "sleep_onset_mse": mse(groups["sleep_onset"], a, cc),
            "sleep_other_mse": mse(groups["sleep_other"], a, cc)}
    # Cross-life cases: the decoded counter after the interaction, per draw, averaged over draws.
    dec = decoders()
    slot = c["slot"]
    n, k = c["counter"].shape[1], c["counter"].shape[2]
    tok = np.stack([c["counter"][:, i, :, slot[i] - 64] for i in range(n)], 1)   # [draws, cases, arms, 16]
    pred = np.zeros(tok.shape[:3], int)
    truth_dec = np.zeros(n, int)
    for sl in (64, 65):
        tree, digit = dec[sl]
        sel = slot == sl
        pred[:, sel] = digit[tree.query(tok[:, sel].reshape(-1, 16).astype(float))[1]].reshape(pred[:, sel].shape)
        truth_dec[sel] = digit[tree.query(c["truth"][sel, sl - 64].astype(float))[1]]
    right = (pred == c["after"][None, :, None]).mean(0)                    # [cases, arms]
    carms = c["arms"].tolist()
    for cc in ("world_off", "world_shuffled", "world_ap1"):
        R["use"][f"counter_changed_on_vs_{cc[6:]}"] = float((pred[:, :, carms.index("world_on")] != pred[:, :, carms.index(cc)]).mean())
    R["cross"] = {"cases": n, "skipped_early": skipped, "decoder_on_truth": float((truth_dec == c["after"]).mean()),
                  "levels": {a: A.reduce(c["world"], right[:, i]) for i, a in enumerate(carms)}}
    for a, cc in [("world_on", "world_off"), ("world_on", "world_shuffled"), ("world_force", "world_on"), ("world_deny8", "world_on"),
                  ("world_on", "world_ap1"), ("world_off", "world_ap1"), ("world_force", "world_off")]:
        R["cross"][f"{a}-{cc}"] = A.reduce(c["world"], right[:, carms.index(a)] - right[:, carms.index(cc)])
    for t in ("drink", "cow", "plant"):
        m = c["tag"] == t
        R["cross"][f"levels_{t}"] = {a: float(right[m, i].mean()) for i, a in enumerate(carms)} | {"n": int(m.sum())}
    log = [json.loads(line) for line in open(OUT / "log_final.jsonl")]
    R["training"] = {key: [r[key] for r in log[:: max(1, len(log) // 12)]] + [log[-1][key]]
                     for key in ("k", "out_norm", "residual", "earlier_life", "empty_soft", "empty_stick", "g1", "world_loss")}
    (HERE / "results.json").write_text(json.dumps(R, indent=1) + "\n")
    return R


if __name__ == "__main__":
    R = main()
    print(json.dumps({k: R[k] for k in ("n", "use")}, indent=1))
