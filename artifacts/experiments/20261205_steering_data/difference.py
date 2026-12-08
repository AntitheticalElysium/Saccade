"""Measure the size and location of action effects in exact TRAIN branch pairs."""

import json
from pathlib import Path

import numpy as np
import torch

from saccade.model import Perception

from .census import RUN, displacement, speed


HERE = Path(__file__).resolve().parent


def summarize(rows):
    return {"pairs": len(rows), **{k: float(np.median([r[k] for r in rows])) for k in
                                    ("distance_px", "changed_pixel_fraction", "cells_for_90pct", "player_cells_share")}}


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    source = HERE.parent / "20261204_ap1_pacman_v2" / "run" / "world" / "ckpt_10.pt"
    snapshot = torch.load(source, map_location="cpu", mmap=True, weights_only=False)
    sensor = Perception(snapshot["cfg"]).eval()
    sensor.load_state_dict({k.removeprefix("perception."): v for k, v in snapshot["model"].items() if k.startswith("perception.")})
    report = {"step_1": [], "step_5": []}
    for row in map(json.loads, (RUN / "train_captured.jsonl").read_text().splitlines()):
        opt = row["values"]
        alt = next(k for k in opt if k != "recorded")
        stem = f"{row['key']}_{row['frame']}"
        images = np.stack([np.memmap(RUN / "train_rgb" / f"{stem}_{k}.rgb", dtype=np.uint8, mode="r", shape=(10, 288, 224, 3))[[0, 4]]
                           for k in ("recorded", alt)])
        padded = np.pad(images, ((0, 0), (0, 0), (0, 0), (32, 32), (0, 0)))
        p, _ = sensor.periphery(torch.from_numpy(padded))
        delta = (p[0] - p[1]).square().mean(-1).numpy()
        coords = np.array([[opt[k]["states"][j][:2] for j in (0, 4)] for k in ("recorded", alt)])
        dist = speed(displacement(coords[0], coords[1]))
        changed = (np.abs(images[0].astype(np.int16) - images[1]).max(-1) > 16).mean(axis=(1, 2))
        for i, h in enumerate((1, 5)):
            values = delta[i]
            mass = values.sum()
            if not mass > 0 or dist[i] < (4 if h == 1 else 16):
                continue
            players = set()
            for px, py in coords[:, i]:
                for x in range(max(0, (px - 8) // 32), min(8, (px + 8) // 32) + 1):
                    for y in range(max(0, (py - 8) // 32), min(8, (py + 8) // 32) + 1):
                        players.add(9 * y + x)
            report[f"step_{h}"].append({"distance_px": dist[i], "changed_pixel_fraction": changed[i],
                                       "cells_for_90pct": np.searchsorted(np.cumsum(np.sort(values)[::-1]), .9 * mass) + 1,
                                       "player_cells_share": values[list(players)].sum() / mass})
    out = {k: summarize(v) for k, v in report.items()}
    (HERE / "differences.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
