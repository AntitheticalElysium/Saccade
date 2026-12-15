"""The named-ghost guard (PLAN.md, Judging; the cap's own target), v4 against v2 on the same roots.
- Roots: Codex's 24 open-play starts (20261206_demo_failure_audit/run/frozen_v2.json, v2-corpus DEV games).
- Each world is warmed on the real history through its own dream session (v2: saccade's WorldSession; v4:
  session.Session, the capped law), then dreams 16 frames self-fed with the recorded keys. Same seed per root in
  both worlds.
- Named ghosts are read on the dream and on the factual frames (each world's encoder and its own refitted reader:
  ghost_read at its calibrated thresholds).
- Scores, as frozen.py's visibility():
  - first-frame misses;
  - late misses (frames 8-15, of the ghosts named on the factual frames);
  - flicker (named appearances and disappearances per frame).
  Paired v4 - v2 by root.
PYTHONPATH=. MAMBA_DETERMINISTIC=1 JAX_PLATFORMS=cpu .venv/bin/python -m artifacts.experiments.20261206_ap1_pacman_v4.ghost_guard V4_CKPT V4_READER"""
import importlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

from saccade import data as D
from artifacts.pacman_display import world as W
from artifacts.pacman_display.readers import StateReader, ghost_read

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
S = importlib.import_module("artifacts.experiments.20261206_ap1_pacman_v4.session")
V2 = EXP / "20261204_ap1_pacman_v2" / "run" / "world" / "ckpt_10.pt"
V2_READER = EXP / "20261205_remake_display" / "run" / "display_ghosts.pt"
DEV = torch.device("cuda")
H = 16


@torch.no_grad()
def named(reader, tokens):
    parts = [torch.cat(x) for x in zip(*(reader.ghosts(t.float()) for t in tokens.reshape(-1, 81, 16).split(128)))]
    xy, _ = ghost_read(parts, reader.ghost_thresholds[:4], float(reader.ghost_thresholds[4]))
    return xy.isfinite().all(-1).cpu().numpy().reshape(*tokens.shape[:2], 4)


@torch.inference_mode()
def world_reads(model, cfg, session, reader, episodes, roots):
    dream, fact = [], []
    for n, (i, q) in enumerate(roots):
        s = session(model, cfg, episodes, i, q, 26654 + n)
        keys = D.episode_fields(episodes[i])["actions_taken"].numpy()
        dream.append(torch.stack([s.step(int(keys[q + h - 1])).periphery for h in range(H)]))
        frames = torch.from_numpy(D.frames_of(episodes[i], q, q + H - 1)).to(DEV)
        fact.append(model.perception.periphery(frames)[0].cpu())
    return named(reader, torch.stack(dream).to(DEV)), named(reader, torch.stack(fact).to(DEV))


def scores(dream, fact):
    per_root = lambda m: m.sum((1, 2))
    late = per_root(~dream[:, 8:] & fact[:, 8:]), per_root(fact[:, 8:])
    first = (~dream[:, 0] & fact[:, 0]).sum(-1), fact[:, 0].sum(-1)
    flicker = (dream[:, 1:] != dream[:, :-1]).sum(-1).mean(1)
    return {"first_named_misses": float(first[0].sum() / first[1].sum()), "late_named_misses": float(late[0].sum() / late[1].sum()),
            "flicker_per_frame": float(flicker.mean()), "factual_flicker_per_frame": float((fact[:, 1:] != fact[:, :-1]).sum(-1).mean()),
            "late_rows": [late[0].tolist(), late[1].tolist()], "flicker_rows": flicker.tolist()}


def main():
    v4_ckpt, v4_reader = Path(sys.argv[1]), Path(sys.argv[2])
    roots = [tuple(r) for r in json.loads((EXP / "20261206_demo_failure_audit" / "run" / "frozen_v2.json").read_text())["open_starts"]]
    episodes = D.load_split({"data": {"corpus": "artifacts/pacman_v2", "monitor_fraction": .05}})["dev"]
    out = {"roots": roots}
    for name, path, rpath, load, session in (("v2", V2, V2_READER, None, W.WorldSession), ("v4", v4_ckpt, v4_reader, S.load, S.Session)):
        reader = StateReader(rpath, DEV)
        model, cfg = W.load_world(path, DEV, reader.world_sha256) if load is None else load(path, DEV)
        out[name] = scores(*world_reads(model, cfg, session, reader, episodes, roots))
        print(name, {k: v for k, v in out[name].items() if not k.endswith("rows")}, flush=True)
        del model
        torch.cuda.empty_cache()
    a, b = (np.array(out[n]["late_rows"][0]) / np.maximum(np.array(out[n]["late_rows"][1]), 1) for n in ("v2", "v4"))
    rng = np.random.default_rng(0)
    for key, d in (("late_miss_rate", b - a), ("flicker", np.array(out["v4"]["flicker_rows"]) - np.array(out["v2"]["flicker_rows"]))):
        boot = [d[rng.integers(len(d), size=len(d))].mean() for _ in range(5000)]
        out[f"v4_minus_v2_{key}"] = [float(d.mean()), *np.percentile(boot, [2.5, 97.5]).tolist()]
        print(key, [round(x, 3) for x in out[f"v4_minus_v2_{key}"]], flush=True)
    (HERE / "run" / "judge" / "ghost_guard.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
