"""Same-weights cap swap on the exact READY boundary and its paired early control."""
import importlib
import json
from pathlib import Path

import numpy as np
import torch

from saccade import data as D, model as M, train as T
from artifacts.pacman_display.readers import StateReader

HERE = Path(__file__).resolve().parent
V4 = importlib.import_module("artifacts.experiments.20261206_ap1_pacman_v4.panel_v4")
OLD = importlib.import_module("artifacts.experiments.20261207_pacman_v4_review.events")
BUNDLE = HERE.parent / "20261207_display_bundle" / "run" / "v4_ckpt10" / "display_ghosts.pt"


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    dev = torch.device("cpu")
    checkpoint = OLD.CHECKPOINT
    world, cfg = V4.S.load(checkpoint, dev)
    reader = StateReader(BUNDLE)
    assert reader.world_sha256 == T.file_sha256(checkpoint)
    eps = D.load_split({"data": {"corpus": "artifacts/pacman_v2", "monitor_fraction": .05}})["dev"]
    exact = json.loads((OLD.LOC.HERE / "run/frozen_probes.json").read_text())["clock"]["roots"][:24]
    result = {}

    def ready(p):
        return (reader.heads.status(p.flatten(1))[:, :6].argmax(-1) == 1).tolist()

    for mode, roots in (("exact", exact), ("early", [(i, t - 8) for i, t in exact])):
        result[mode] = {k: [] for k in ("factual", "native", "cap_zero_all_history", "cap_zero_current_record")}
        for j in range(0, len(roots), 8):
            rows = roots[j:j + 8]
            keys = torch.tensor([int(D.episode_fields(eps[i])["actions_taken"][t - 1]) for i, t in rows])[:, None]
            look = torch.full((len(rows), 1, 2), 4, dtype=torch.long)
            pictures = torch.from_numpy(OLD.rgb(eps, rows))
            result[mode]["factual"].extend(ready(world.perception.periphery(pictures)[0]))
            clean_cfg = {**cfg, "record": {**cfg["record"], "denoiser_noise": 0.}}
            native = V4.SHORT.P.stack_snaps([V4.warm_short(world, cfg, eps, i, t, 96) for i, t in rows])
            clean = V4.SHORT.P.stack_snaps([V4.warm_short(world, clean_cfg, eps, i, t, 96) for i, t in rows])
            for name, state, read in (("native", native, native[4]),
                                      ("cap_zero_current_record", native, native[3]),
                                      ("cap_zero_all_history", clean, clean[4])):
                cache, _, belief, _, _, shapes = state
                for seed in (40732, 40809):
                    generated = M.sample(world.denoiser, shapes, keys, (world.belief.memory(belief), read[:, None]),
                                         look, cache, cfg, torch.Generator().manual_seed(seed + rows[0][0]))
                    result[mode][name].extend(ready(generated[0][:, 0]))
        print(mode, {k: sum(v) for k, v in result[mode].items()}, flush=True)
    (HERE / "run" / "ready_cap.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
