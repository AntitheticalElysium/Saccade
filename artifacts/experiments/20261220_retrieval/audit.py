"""Independent comparisons against the archived Phase 3 scorer and the actual training exposure."""

from pathlib import Path
import json, numpy as np

ROOT = Path(__file__).resolve().parent
P = ROOT.parent
H = P / "20261219_belief_audit"
SRC = P / "20261218_memory_in_belief"


def stored():
    u = np.load(H / "updates.npz")
    old = np.load(H / "binding.npz")
    table = {}
    for c in [600, 1200, 1800]:
        get = lambda k: old[f"{c}_{k}"]
        v = dict(
            median_logodds=np.median(get("gap"), axis=0),
            mean_mass=get("any_match").mean(0),
            hit=get("top_hit").sum(0),
            uniform=get("uniform").mean(),
            conditional=get("without_blank").mean(0),
            heads=get("blank").mean(0),
            median_count=np.median(get("count")),
        )
        table[c] = v
    logs = [json.loads(line) for line in (SRC / "run/log_final.jsonl").read_text().splitlines()]
    sched = {}
    for cut in [50, 100, 150, 240, 600, 1200, 1800]:
        logs_at = [l for l in logs if max(0, cut - 50) <= l["k"] < cut]
        sched[cut] = {
            k: int(u[k][:cut].sum()) for k in ["strict", "from_other", "novel_flow", "usable", "reader_strict"]
        }
        sched[cut].update(
            {k: float(np.mean([r[k] for r in logs_at])) for k in ["empty_soft", "empty_stick", "earlier_life"]}
        )
    d = np.load(H / "replay.npz")
    age = d["ages"].sum(0) / d["n"].sum()
    val = dict(states=table, exposure=sched, fourth_newest=age[3, 0])
    (ROOT / "trajectory.json").write_text(json.dumps(val, indent=1, default=lambda x: x.tolist()) + "\n")


def check():
    z = np.load(ROOT / "pressure.npz")
    ref = np.load(H / "binding.npz")
    assert len(z["w"]) == 752 and len(np.unique(z["w"])) == 48
    assert np.array_equal(z["w"], ref["1800_w"]) and np.array_equal(z["t"], ref["1800_t"])
    assert np.array_equal(z["ng"], ref["1800_choices"])
    assert np.array_equal(z["n"], ref["1800_count"])
    err = abs(z["mass"] - ref["1800_any_match"])
    print("activation and binding", z["err"].max(), np.quantile(err, [0.5, 0.95, 0.99, 1]))
    assert z["conflict"].sum() == 508 and z["err"].max() < 0.025
    for k in ["norm", "loss", "good_gradient", "total_gradient", "preference", "percentile"]:
        assert np.isfinite(z[k]).all(), k
    x = np.load(ROOT / "spatial.npz")
    assert len(np.unique(x["w"])) == 96
    assert (x["meta"][:, 0] > x["meta"][:, 3] + 8).all()
    assert np.min(x["meta"][:, 2]) > 0
    assert abs(x["sc"][:, :, 0] - x["sc"][:, :, -1]).max() < 0.0001
    assert np.isfinite(x["sc"]).all()
    for name in ["eye", "mamba"]:
        for mode in ["base", "variable"]:
            data = json.loads((ROOT / f"{name}_{mode}.json").read_text())
            for key, entry in data.items():
                assert entry["reference"] < 0.00002
                f = np.load(ROOT / "run" / f"{key}.npz")
                assert (f["mass"] < 1.001).all() and (f["mass"] >= 0).all()
                if mode == "variable":
                    i = json.loads((ROOT / "capability.json").read_text())[key]["all_correct"]
                    assert i["n"] == 1986 and i["deny"] == 0
    print("repeat, masks, eligibility, case order, model parity and conflicting-cue checks passed")


if __name__ == "__main__":
    import sys

    for item in sys.argv[1:]:
        globals()[item]()
