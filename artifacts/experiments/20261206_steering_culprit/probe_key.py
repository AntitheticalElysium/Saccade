"""Where does the key's effect live? Teacher-forced, frozen world, Codex's 96 sealed right-angle DEV roots
(20261205_pacman_v3_data/run/sealed_dev_panel.json): warm on the real history [0, frame), then the denoiser's
x-prediction of frame `frame` from pure noise (tau = 0, finest step: the world's conditional mean) under each key
routing, against the engine's own turn and straight frames encoded by the same perception.

lambda = the prediction's projection on (turn frame - straight frame), over the cells where the two differ:
1 = the turn frame, 0 = the straight frame. If the world puts probability q on turning (two modes), lambda ~ q.
Routings (key seen by the denoiser's adaLN | by Mamba's last action token): TT, SS, TS, ST (T turn key, S straight).
Also tau = 0.25 / 0.5 from a noised midpoint of the two engine frames (an ambiguous input; the key must decide).

PYTHONPATH=. MAMBA_DETERMINISTIC=1 .venv/bin/python -m artifacts.experiments.20261206_steering_culprit.probe_key WORLD CKPT"""
import json
import sys
import zlib
from pathlib import Path

import numpy as np
import torch

from saccade import data as D, model as M, train as T
from artifacts.pacman_display.world import WorldSession, load_world

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
DATA = EXP / "20261205_pacman_v3_data"
RUNS = {"v2": EXP / "20261204_ap1_pacman_v2" / "run" / "world", "v3": EXP / "20261206_ap1_pacman_v3" / "run" / "world"}
DEV = torch.device("cuda")


def engine_frame(branch):
    """The first frame of an arm's tape, padded to the observation (288 x 288)."""
    data, size = (DATA / branch["path"]).read_bytes(), branch["sizes"][0]
    f = np.frombuffer(zlib.decompress(data[:size]), np.uint8).reshape(288, 224, 3)
    return np.pad(f, ((0, 0), (32, 32), (0, 0)))


@torch.inference_mode()
def main():
    name, ckpt = sys.argv[1], sys.argv[2]
    path = Path(ckpt) if ckpt.endswith(".pt") else RUNS[name] / f"{ckpt}.pt"   # a run's checkpoint, or a file (pilots)
    model, cfg = load_world(path, DEV)
    ckpt = path.stem
    eps = D.load_split(cfg)["dev"]
    panel = json.loads((DATA / "run" / "sealed_dev_panel.json").read_text())
    den, k = model.denoiser, model.denoiser.k_max
    e_max = k.bit_length() - 1
    rows = []
    for i, r in enumerate(panel["trials"]):
        w = WorldSession(model, cfg, eps, r["source_index"], r["frame"], 1206 + i)
        kt, ks = r["branches"]["turn"]["keys"][0], r["branches"]["straight"]["keys"][0]
        look = torch.as_tensor(D.fixation_prior(np.random.default_rng(i), (1, 1)), device=DEV)
        with T.autocast(DEV, cfg):
            frames = torch.as_tensor(np.stack([engine_frame(r["branches"][a]) for a in ("turn", "straight")]))[:, None].to(DEV)
            tgt = model.perception.periphery(frames)[0][:, 0].float()            # [2, 81, C]: turn, straight
            diff = (tgt[0] - tgt[1]).norm(dim=-1)                                # per cell
            cells = diff >= 0.25 * diff.max()
            axis = (tgt[0] - tgt[1])[cells]
            beliefs = {}
            for key in (kt, ks):
                a = torch.full((1, 1), key, device=DEV, dtype=torch.long)
                b, _ = model.belief(model.belief.tokens(*w.pending, a), w.carry)
                beliefs[key] = b[:, -1:]
            record = (w.noisy_record if w.noisy else w.record)[:, None]
            gen = torch.Generator(device=DEV).manual_seed(1206 + i)
            eps_p = torch.randn((1, 1, *w.shapes[0]), device=DEV, generator=gen)
            eps_v = torch.randn((1, 1, *w.shapes[2]), device=DEV, generator=gen)
            g0 = torch.zeros((1, 1, *w.shapes[1]), device=DEV)
            mid = tgt.mean(0)[None, None]
            out = {"turn_key": kt, "straight_key": ks, "cells": int(cells.sum()), "gap": float(axis.norm())}
            for tau_i in (0, 2, 4):                                              # tau = 0, 0.25, 0.5
                tau = tau_i / k
                p_in = (1 - tau) * eps_p + tau * mid
                code = torch.full((1, 1), M.shortcut_code(tau_i, e_max, k), device=DEV)
                for route, (adaln, mamba) in {"TT": (kt, kt), "SS": (ks, ks), "TS": (kt, ks), "ST": (ks, kt)}.items():
                    pa = torch.full((1, 1), adaln, device=DEV, dtype=torch.long)
                    o, _ = den.step((p_in, g0, eps_v), code, pa, (model.belief.memory(beliefs[mamba]), record), look, w.cache)
                    pred = o[0][0, 0].float()
                    lam = float(((pred - tgt[1])[cells] * axis).sum() / axis.pow(2).sum())
                    out[f"lambda_{route}_tau{tau_i}"] = lam
        rows.append(out)
        if i % 24 == 0:
            print(i, {k_: round(v, 3) for k_, v in out.items() if k_.startswith("lambda") and "tau0" in k_}, flush=True)
    HERE.joinpath("run").mkdir(exist_ok=True)
    (HERE / "run" / f"probe_key_{name}_{ckpt}.json").write_text(json.dumps(rows) + "\n")
    for tau_i in (0, 2, 4):
        print(f"{name} {ckpt} tau {tau_i}/8: mean lambda", {route: round(float(np.mean([r[f'lambda_{route}_tau{tau_i}'] for r in rows])), 3)
                                                         for route in ("TT", "SS", "TS", "ST")})


if __name__ == "__main__":
    main()
