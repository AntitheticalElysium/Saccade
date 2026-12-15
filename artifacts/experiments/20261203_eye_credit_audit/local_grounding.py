"""Paired CPU reconstruction readout of the two 2,000-update pilot checkpoints."""
import json
from pathlib import Path

import numpy as np
import torch

from .audit import A, C, D, E, M, HUD_WINDOW, WIN

HERE = Path(__file__).resolve().parent
MAP_WINDOWS = np.flatnonzero((WIN < 63).all(1))
OTHER_HUD = int(np.flatnonzero((C.CENTRES.numpy() == [7, 7]).all(1))[0])


@torch.no_grad()
def run():
    eye, cfg, eye_ckpt = E.load(E.OUT / "eye/model_2000.pt")
    chooser, _, chooser_ckpt = E.load(E.OUT / "chooser/model_2000.pt")
    start, _, _ = E.load("start")
    assert eye_ckpt["update"] == chooser_ckpt["update"] == 2000
    sub, episodes, grids, offsets, _ = E.readout_panel(cfg, False)
    rng = np.random.default_rng(120319)
    out = {k: [] for k in ("focus", "other_hud", "map_random", "map_creature")}
    for i, ep in enumerate(episodes):
        times = np.arange(16, 256, 8)
        frames = D.RP.episode_fields(ep.shard, ep.slot)["observations"]
        mob = grids[i]["grid"][times].reshape(len(times), 63)[:, WIN[MAP_WINDOWS]].astype(bool).sum(-1)
        window = {"focus": (times, np.full(len(times), HUD_WINDOW)),
                  "other_hud": (times, np.full(len(times), OTHER_HUD)),
                  "map_random": (times, rng.choice(MAP_WINDOWS, len(times))),
                  "map_creature": (times[mob.any(1)], MAP_WINDOWS[mob[mob.any(1)].argmax(1)])}
        for group, (ts, ws) in window.items():
            if not len(ts):
                continue
            fix = C.CENTRES[ws]
            crop = M.crop(frames[ts], fix)
            y = M.cell_pixels(crop).float()/127.5 - 1
            cells = M.window(fix)
            preds = []
            for mdl in (eye, chooser, start):
                x = mdl.perception(frames[ts], fix)
                pred = mdl.pixels.mean(mdl.tsp.reconstruct(x.g, x.v, cells))
                preds.append((y - pred).square().mean((-2, -1)).numpy())
            out[group].append((np.full(len(ts), i), sub["s_light"][offsets[i] + ts] < .5, *preds))
    combined = {}
    for name, rows in out.items():
        ids, night, eye_err, chooser_err, start_err = (np.concatenate(a) for a in zip(*rows))
        panel = A.Panel(ids)
        groups = (("all", np.ones(len(ids), bool)), ("day", ~night), ("night", night))
        comparisons = (("eye", "chooser", eye_err, chooser_err), ("eye", "start", eye_err, start_err),
                       ("chooser", "start", chooser_err, start_err))
        combined[name] = {}
        for group, m in groups:
            combined[name][group] = {}
            for first, second, a, b in comparisons:
                r = panel.paired(a, b, m)
                combined[name][group][f"{first}_vs_{second}"] = dict(
                    n=r["n"], **{first: r["fine"], second: r["blur"]},
                    relative_error_delta=[-v for v in (r["relative_b_minus_f"][0],
                                           *reversed(r["relative_b_minus_f"][1:]))])
    (HERE / "local_grounding.json").write_text(json.dumps(combined, indent=2)+"\n")
    for k, r in combined.items():
        print(k, r["all"], flush=True)


if __name__ == "__main__":
    run()
