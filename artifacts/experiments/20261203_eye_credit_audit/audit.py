"""Score held-out future crops and estimate exposure without training or CUDA."""
import importlib
import json
from pathlib import Path

import numpy as np
import torch

E = importlib.import_module("artifacts.experiments.20261202_eye_finetune.eye")
A = importlib.import_module("artifacts.experiments.20261203_eye_evidence_cpu.analyse")
M, D, C = E.M, E.D, E.C
HERE = Path(__file__).resolve().parent
EVIDENCE = HERE.parent / "20261203_eye_evidence_cpu"
WIN = C.WIN.numpy()
HUD_WINDOW = 42


def exposure():
    path = HERE.parent / "20261123_eye_drives" / "drives.npz"
    with np.load(path) as f:
        z = {k: f[k] for k in ("episode", "ent", "night", "p")}
    all_windows = np.ones(49, dtype=bool)
    candidates = {"map_only": (WIN < 63).all(1), "all_overlaps": all_windows}
    fixed = np.full(49, 0.2 / 49)
    fixed[HUD_WINDOW] += 0.8
    result = {}
    panel = A.Panel(z["episode"])
    for name, windows in candidates.items():
        contains = z["ent"] & windows
        rates = dict(uniform=contains.mean(1), chooser=(contains * z["p"]).sum(1),
                     fixed=contains @ fixed)
        result[name] = {}
        for phase, times in (("night", z["night"]), ("day", ~z["night"])):
            possible = times & contains.any(1)
            result[name][phase] = {
                "frames": int(times.sum()), "eligible": int(possible.sum()),
                "conditional_exposure": {k: panel.mean(v, possible) for k, v in rates.items()},
            }
            use = np.ones(len(times), bool)
            result[name][phase]["expected_per_1000_frames"] = {
                k: [1000 * x for x in panel.mean(v * times, use)] for k, v in rates.items()
            }
    return result


@torch.no_grad()
def future_crops(tag):
    which = "start" if tag == "start" else E.OUT / "eye" / "model_3000.pt"
    model, cfg, _ = E.load(which)
    _, eps, grids, _, _ = E.readout_panel(cfg, False)
    with np.load(EVIDENCE / f"{tag}.npz") as f:
        z = dict(f)
    hud = z["window"] == HUD_WINDOW
    mode = z["still"] & np.where(hud, z["six_unchanged"], z["creatures_stable"])
    ix = np.flatnonzero(mode)
    scores = {k: np.full((len(mode), 2), np.nan) for k in ("crop_nll", "target_nll", "crop_mse")}
    for a in range(0, len(ix), 64):
        rows = ix[a:a+64]
        future = z["t"][rows] + 1
        ep = z["ep"][rows]
        frames = torch.stack([D.RP.episode_fields(eps[j].shard, eps[j].slot)["observations"][t] for j, t in zip(ep, future)])
        fix = C.CENTRES[z["window"][rows]]
        cells = M.window(fix)
        p, v = C.coarse(model.perception, frames)
        pix = M.cell_pixels(M.crop(frames, fix))
        target = np.stack([np.r_[grids[j]["grid"][t].reshape(-1) > 0, np.zeros(18, dtype=bool)][w]
                           for j, t, w in zip(ep, future, cells.numpy())])
        target[hud[rows]] = np.isin(cells[hud[rows]].numpy(), [63, 64, 65])
        for k, state in enumerate(("bf", "bb")):
            logits = model.tsp.predict(torch.from_numpy(z[state][rows]), p, v, cells)
            mean, log_scale = model.pixels(logits, v, cells)
            nll = M.pixel_nll(mean.float(), log_scale, pix).mean(-1).numpy()
            err = (mean.float().sub(pix.float() / 127.5 - 1)).square().mean((-1, -2)).numpy()
            scores["crop_nll"][rows, k] = nll.mean(1)
            scores["crop_mse"][rows, k] = err
            scores["target_nll"][rows, k] = (nll * target).sum(1) / np.where(target.any(1), target.sum(1), np.nan)
    panel = A.Panel(z["ep"])
    groups = {"hud_stable": hud, "hud_exact_repeat": hud & z["exact_repeat"],
              "creature_stable": ~hud, "creature_stable_night": ~hud & z["night"],
              "creature_stable_day": ~hud & ~z["night"]}
    return {name: {**{f: panel.paired(*values.T, mask & mode) for f, values in scores.items()},
                   "repeat_drive": panel.paired(z["drive_fine"], z["drive_blur"], mask & mode)}
            for name, mask in groups.items()}


if __name__ == "__main__":
    result = dict(exposure=exposure(), predictive={k: future_crops(k) for k in ("start", "eye_3000")})
    (HERE / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(HERE / "results.json")
