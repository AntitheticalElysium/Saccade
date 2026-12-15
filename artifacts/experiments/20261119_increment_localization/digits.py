"""Verify that moves along the update direction are actual inventory digits."""
import argparse
import importlib
import json

import numpy as np
import torch

from . import localize as L


@torch.no_grad()
def main(centered=False):
    L.M.FunctionalMamba3.forward = L.mamba3_cpu
    model, cfg, sha = L.load("p15", 10)
    s2 = importlib.import_module("artifacts.experiments.20261119_s2.s2")
    saved = torch.load(s2.HERE / "readers.pt", map_location="cpu", weights_only=False)
    assert sha == saved["checkpoint_sha256"]
    reader = L.S.MLP(296, {"hud": 160, "sleep": 2}).eval()
    reader.load_state_dict(saved["hud"])
    bank = np.load(L.HERE / "bank.npz")
    conditions = [(L.NOOP, 0), (L.DO, 1)]
    rows = []

    for item in (("coal_1",) if centered else ("coal_1", "stone_2")):
        hud_index = s2.HUD.index(item.split("_")[0])
        slot = L.CV.MINING[item.split("_")[0]][2]
        sham = 69 if slot != 69 else 68

        def read(p, v):
            return reader(s2.hud_x(p, v))["hud"].reshape(-1, 16, 10)[:, hud_index].argmax(-1)

        for i in np.flatnonzero(bank["kind"] == item)[:16]:
            row = bank["rows"][i]
            hist, a, r, d, fix, future = L.history_frames(model, cfg, row, bank["endpoints"][i])
            endpoints = read(future.p, future.v).tolist()
            assert endpoints == [int(item[-1]), int(item[-1])+1], (item, row, endpoints)
            reads, rec = L.record_tape(model, hist.p, slot)
            prev, now = L.belief_tape(model, hist, a, r, d, reads)
            out = {"item": item, "episode": int(row[0]), "t": int(row[1]), "true": endpoints}
            variants = (("native", None, 1.), ("half", slot, .5), ("off", slot, 0.), ("sham", sham, 0.))
            for label, target, scale in variants:
                seed = torch.Generator().manual_seed(6111903 + int(i))
                _, (p, v) = L.physical(model, cfg, hist, a, fix, prev, now, rec, target,
                                       conditions, seed, False, record_scale=scale, include_lighting=True,
                                       center_record=centered)
                out[label] = read(p, v).reshape(2, L.DRAWS).tolist()
                out[f"{label}_map"] = L.read_positions(p, future, [int(row[-1])]).reshape(2, L.DRAWS).tolist()
            rows.append(out)
            if len(rows) % 8 == 0:
                print(item, len(rows), flush=True)

        output = "CENTERED_DIGITS.json" if centered else "EXACT_DIGITS.json"
        (L.HERE / output).write_text(json.dumps({"checkpoint": sha, "rows": rows}, indent=1) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--centered", action="store_true")
    main(parser.parse_args().centered)
