"""v3 against v2 on steering (PLAN.md, Judging), each world read by its own factual tracker (the world test's fit on its
own real TRAIN tokens), GPU, one seed per root shared by all arms of that root. Dreams use the demo's WorldSession,
which carries each checkpoint's history contract (v3: record.noisy_denoiser).
- sealed: Codex's 96 exact right-angle DEV roots (20261205_pacman_v3_data/run/sealed_dev_panel.json), arms turn,
  straight, release, late, 16 frames each; positions saved for Codex's scorer (score.py --positions)
- junctions: the 80 real DEV junctions where the game turned Pac-Man in the next frame (the 12-05 test): the
  player's key against no key, the first two dreamed frames
- held: the held-key panel (20261205_pacman_canonical/run/held_panel.json; FINAL games, one start per game), the key with the
  widest engine separation held for 10 frames, against the engine's branch
PYTHONPATH=. MAMBA_DETERMINISTIC=1 .venv/bin/python -m artifacts.experiments.20261206_ap1_pacman_v3.steering [TAG]"""
import importlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

from saccade import data as D
from artifacts.pacman_display.world import WorldSession, load_world

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
TAG = sys.argv[1] if len(sys.argv) > 1 else "ckpt_10"
WORLDS = {"v2": EXP / "20261204_ap1_pacman_v2" / "run", "v3": HERE / "run"}
DIAG = importlib.import_module("artifacts.experiments.20261204_ap1p_world_test.diagnose")
J = importlib.import_module("artifacts.experiments.20261204_ap1p_world_test.judge")
DEV = torch.device("cuda")
CORPUS = {"data": {"corpus": "artifacts/pacman_v2", "monitor_fraction": .05}}
w = lambda v: np.array([(v[..., 0] + 112) % 224 - 112, v[..., 1]]).T if v.ndim > 1 else np.array([(v[0] + 112) % 224 - 112, v[1]])
cos = lambda a, b: float(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-9))


def tracker(run):
    diag = run / "diagnose" if TAG == "ckpt_10" else run / f"diagnose_{TAG}"
    t = DIAG.Tracker().to(DEV).eval()
    t.load_state_dict(torch.load(diag / "readers.pt", map_location=DEV, weights_only=True)["tracker"])
    return t


@torch.inference_mode()
def rollout(model, cfg, eps, e, prefix, keys, seed, track):
    """Warm on frames [0, prefix), then one dreamed frame per key -> Pac-Man's position per frame (NaN: absent)."""
    world = WorldSession(model, cfg, eps, e, prefix, seed)
    out = []
    for k in keys:
        p = world.step(int(k)).periphery[None].to(DEV).float()
        xy, _ = track.read(p)
        out.append(xy[0].cpu().numpy())
        if world.terminal:
            break
    out += [np.full(2, np.nan)] * (len(keys) - len(out))
    return np.stack(out)


def main():
    p = np.load(EXP / "20261204_pacman_corpus_v2" / "run" / "positions_v2.npz")
    off = np.r_[0, np.cumsum(p["lengths"])]
    kix = {str(k): i for i, k in enumerate(p["keys"])}
    pos = lambda ep: p["pos"][off[kix[ep.key]]:off[kix[ep.key]] + ep.T + 1]
    sealed = json.loads((EXP / "20261205_pacman_v3_data" / "run" / "sealed_dev_panel.json").read_text())
    junctions = json.loads((HERE / "junctions_dev.json").read_text())     # the 12-05 test's starts (e: DEV index, s: frame)
    limit = int(os.environ.get("LIMIT", 0)) or None                     # a smoke: the first LIMIT of each panel
    sealed["trials"], junctions = sealed["trials"][:limit], junctions[:limit]
    held = {}
    for q in json.loads((EXP / "20261205_pacman_canonical" / "run" / "held_panel.json").read_text()):
        held.setdefault(q["key"], q)
    held = dict(list(held.items())[:limit])
    report = {}
    only = os.environ.get("WORLD")                                      # one world per process (parallel runs)
    parts = os.environ.get("PARTS", "sealed,junctions,held").split(",")
    for name, run in WORLDS.items():
        if only and name != only:
            continue
        model, cfg = load_world(run / "world" / f"{TAG}.pt", DEV)
        split, track = D.load_split(cfg), tracker(run)
        eps = split["dev"]
        out = {}
        arms = ("turn", "straight", "release", "late")
        tracks = {a: [] for a in arms}
        for i, r in enumerate(sealed["trials"] if "sealed" in parts else []):
            assert eps[r["source_index"]].key == r["key"]
            for a in arms:
                tracks[a].append(rollout(model, cfg, eps, r["source_index"], r["frame"], r["branches"][a]["keys"], 1206 + i, track))
        if "sealed" in parts:
            np.savez(HERE / "run" / f"sealed_{name}_{TAG}{'_smoke' if limit else ''}.npz", sites=np.array([(r["key"], r["frame"]) for r in sealed["trials"]]),
                     **{a: np.stack(v) for a, v in tracks.items()})
        rows = []
        for i, r in enumerate(junctions if "junctions" in parts else []):
            ep = eps[r["e"]]
            P, s, f = pos(ep), r["s"], D.episode_fields(ep)
            old, new = w(P[s - 1] - P[s - 2]), w(P[s] - P[s - 1])
            a, b, c = P[s - 2], P[s - 1], P[s]
            h = abs(b[0] - a[0]) > abs(b[1] - a[1])
            pv = (c[0], b[1]) if h else (b[0], c[1])
            col, row = int((pv[0] - 32) // 8), int(pv[1] // 8)
            dx, dy = (int(np.sign(b[0] - a[0])), 0) if h else (0, int(np.sign(b[1] - a[1])))
            res = {"e": r["e"], "s": s, "open": bool(J.floor(col + dx, row + dy))}
            for arm, keys in (("key", f["actions_taken"][s - 1:s + 1].tolist()), ("none", [0, 0])):
                xy = rollout(model, cfg, eps, r["e"], s, keys, 1206 + i, track)
                m1, m2 = w(xy[0] - P[s - 1]), w(xy[1] - P[s - 1])
                res[arm] = ("lost" if np.isnan(m1).any() else "stop" if np.linalg.norm(m1) < 1.5 else "turn" if cos(m1, new) > .7
                            else "straight" if cos(m1, old) > .7 else "other",
                            None if np.isnan(m2).any() else bool(float(m2 @ new) / max(float(np.linalg.norm(new)), 1e-9) > 3))
            rows.append(res)
        out["junctions"] = rows
        hrows = []
        for j, q in enumerate(held.values() if "held" in parts else []):
            k = max(q["options"], key=lambda x: x[1])[0]
            ep = split["final"][q["index"]]                               # the held panel's games are FINAL (held.py)
            assert ep.key == q["key"]
            truth = np.array(q["real"][k])[:, :2].astype(float)
            P = pos(ep)
            xy = rollout(model, cfg, split["final"], q["index"], q["frame"], [int(k)] * 10, 1206 + j, track)
            d = np.linalg.norm(w(xy - truth), axis=-1)
            first, true_first = w(xy[0] - P[q["frame"] - 1]), w(truth[0] - P[q["frame"] - 1])
            hrows.append({"key": q["key"], "within_8px": [bool(x <= 8) for x in d],
                          "first_direction": None if np.isnan(first).any() else bool(np.linalg.norm(true_first) > 1.5 and cos(first, true_first) >= .85)})
        out["held"] = hrows
        report[name] = out
        print(name, "done", flush=True)
    (HERE / "run" / f"steering_{TAG}{'_' + only if only else ''}{'_smoke' if limit else ''}.json").write_text(json.dumps(report) + "\n")


if __name__ == "__main__":
    main()
