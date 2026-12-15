"""Paired error, sensitivity and uptake of the source glimpse."""
import importlib
import json
from pathlib import Path

import numpy as np

P = importlib.import_module("artifacts.experiments.20261203_eye_evidence_cpu.analyse").Panel
OUT = Path(__file__).resolve().parent / "run"
MODES = ("native", "odds4", "odds16", "less_coarse", "less_coarse_odds16")


def score(z, witness):
    source = {int(n) * 2 + int(k): int(c) for n, c, k in witness["chosen"]}
    index = z["witness_index"]
    j = np.array([source[2*int(n)+int(k)] for n, k in zip(index, z["kind"])])
    cells = z["cells"]
    np.testing.assert_array_equal(cells, witness["cells"][index])
    np.testing.assert_array_equal(z["target_cell"], cells[np.arange(len(cells)), j])
    np.testing.assert_array_equal(z["ts"], witness["ts"][index])
    np.testing.assert_array_equal(z["ep"], witness["ep"][index])
    loss = z["loss"]
    assert loss.shape[1:3] == (len(MODES), 3)
    assert np.isfinite(loss[:, :, :2]).all()
    assert z["parity"].max() == 0.
    out = {}
    a = np.arange(len(cells))
    w = witness["scores"].transpose(1, 3, 0, 2)[index, j]
    native = loss[a, 0, :, z["target_cell"]]
    p = P(z["ep"])
    for name, mask in (("witness", z["kind"] == 1), ("control", z["kind"] == 0)):
        z1 = {"n": int(mask.sum()), "episodes": len(np.unique(z["ep"][mask])),
              "readers": [p.paired(x[:, 0], x[:, 1], mask) for x in w.transpose(1, 0, 2)]}
        z1["reader_sharp_vs_coarse"] = [p.paired(w[:, i, 0], w[:, 0, 0], mask) for i in (1, 2)]
        z1["reward"] = p.paired(*z["reward"].T, mask)
        exceed = mask & (w[:, 1:, 0].max(1) < native[:,1])
        z1["reader_beats_native"] = int(exceed.sum())
        z1["reader_beats_native_case_means"] = (native[exceed, :2].mean(0).tolist() if exceed.any() else None)
        out[name] = z1
        for where, vals, shifts, belief in (
            ("cell", loss[a, :, :, z["target_cell"]], z["shifts"][a, :, z["target_cell"]],
             z["belief_loss"][a, :, z["target_cell"]]),
            ("map", loss[..., :63].mean(-1), z["shifts"][..., :63].mean(-1), z["belief_loss"][..., :63].mean(-1)),
        ):
            v = {}
            for m, mode in enumerate(MODES):
                sharp, blur, shuffled = vals[:, m].T
                orig_s, orig_b, _ = vals[:, 0].T
                attn = z["attention"][:, m, :2]
                v[mode] = {
                    "gain": p.paired(sharp, blur, mask),
                    "sharp_vs_shuffled": p.paired(sharp, shuffled, mask),
                    "sharp_absolute_vs_native": p.paired(sharp, orig_s, mask),
                    "blur_absolute_vs_native": p.paired(blur, orig_b, mask),
                    "gain_added_by_intervention": p.mean(blur - sharp - (orig_b - orig_s), mask),
                    "RMS_displacement": p.mean(shifts[:, m], mask),
                    "attention_mean_percent": (attn[mask].mean(axis=(0, 1)) * 100).tolist(),
                }
            v["belief_with_sharp_route"] = p.paired(belief[:, 0], vals[:, 0, 0], mask)
            v["belief_with_blur_route"] = p.paired(belief[:, 1], vals[:, 0, 1], mask)
            v["both"] = p.paired(belief[:, 0], vals[:, 0, 1], mask)
            z1[where] = v
    return out


def history_check(normal, blur):
    pair = {(int(ep),int(t)):i for i,(ep,t,k) in
            enumerate(zip(normal["ep"],normal["ts"],normal["kind"])) if k == 1}
    ix = np.array([pair[int(ep),int(t)] for ep,t in zip(blur["ep"],blur["ts"])])
    np.testing.assert_array_equal(blur["witness_index"],normal["witness_index"][ix])
    np.testing.assert_array_equal(blur["cells"],normal["cells"][ix])
    row = np.arange(len(ix))
    cell = blur["target_cell"]
    both = blur["loss"][row,:,cell]
    base = normal["loss"][ix,0,:2,cell]
    p = P(blur["ep"])
    use = np.ones(len(ix),bool)
    return {"n":len(ix), "episodes":len(np.unique(blur["ep"])),
            "original":p.paired(*base.T,use), "blur_history":p.paired(*both.T,use),
            "added_gain":p.mean((both[:,1]-both[:,0])-(base[:,1]-base[:,0]),use),
            "blur_base_change":p.paired(base[:,1],both[:,1],use)}


if __name__ == "__main__":
    with np.load(OUT / "part0.npz") as a, np.load(OUT / "part1.npz") as b:
        replay={k:np.concatenate((a[k],b[k])) for k in a.files}
    with np.load(OUT / "witness.npz") as b:
        assert len(replay["ep"]) == len(b["chosen"]) == 144
        result = score(replay, b)
    if (OUT/"history_blur.npz").exists():
        with np.load(OUT/"history_blur.npz") as h:
            check=history_check(replay,h)
        (OUT/"history_check.json").write_text(json.dumps(check,indent=2)+"\n")
    (OUT / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    for name, z in result.items():
        print(name, z["n"], z["episodes"], "reward", z["reward"]["b_minus_f"])
        for region in ("cell", "map"):
            print(region)
            for mode in MODES:
                group = z[region][mode]
                print(mode, {key: np.round(group[key]["b_minus_f"], 7).tolist()
                             for key in ("gain", "sharp_absolute_vs_native", "blur_absolute_vs_native")},
                      "rms", round(group["RMS_displacement"][0], 6),
                      "mass", np.round(group["attention_mean_percent"], 3).tolist())
            print("belief only", z[region]["belief_with_blur_route"]["b_minus_f"],
                  "total", z[region]["both"]["b_minus_f"])
