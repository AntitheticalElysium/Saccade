"""Would more or newer data fix the steering? Coverage predicts that v2 steers better on the junctions it trained on (each
TRAIN transition visited about 12 times in its 12.8 M frames) than on held-out ones. The learning signal predicts the
same weak response on both (the Craftax increment audit's familiar test found the same on P1.5's coal and stone).
Natural decisive turns (Pac-Man moving, the key held on the step into frame t perpendicular to his motion at t-1, and
he turned that way; info_probe's rule), 128 TRAIN and 128 DEV, the same seed and rule. Warm v2 on the real history
[0, t), then its x-prediction of frame t at tau = 0 (shared noise) under the factual key and under the straight-on key
(his motion at t-1), the key given to both routes (probe_key's TT / SS). Over the 3 x 3 cells around him at t-1:
- g:      how far the factual key moves the prediction from the straight-key one toward the true frame:
          <x_turn - x_straight, x_true - x_straight> / |x_true - x_straight|^2 (1 = all the way, 0 = the key does nothing)
- closer: the factual-key prediction is nearer the true frame than the straight-key one
PYTHONPATH=. MAMBA_DETERMINISTIC=1 .venv/bin/python -m artifacts.experiments.20261206_steering_culprit.familiar [CKPT]"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

from saccade import data as D, model as M, train as T
from artifacts.pacman_display.world import WorldSession, load_world

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
POS = dict(np.load(EXP / "20261204_pacman_corpus_v2" / "run" / "positions_v2.npz"))
OFF = np.r_[0, np.cumsum(POS["lengths"])]
KIX = {str(k): i for i, k in enumerate(POS["keys"])}
DIRS = np.array([[0, -1], [-1, 0], [0, 1], [1, 0]], float)                 # keys 1..4: up, left, down, right
DEV = torch.device("cuda")
N = 128


def turns(eps, rng):
    """(episode index, t, factual key, straight key, Pac-Man's cell at t-1) at N decisive turns drawn uniformly."""
    rows = []
    for e, ep in enumerate(eps):
        if ep.key not in KIX:
            continue
        f = D.episode_fields(ep)
        acts, gs = f["actions_taken"].numpy(), f["game_state"].numpy()
        p = POS["pos"][OFF[KIX[ep.key]]:OFF[KIX[ep.key] + 1]]
        for t in range(64, min(len(p), ep.T + 1)):
            if not (gs[t - 2:t + 1] == 0).all() or not np.isfinite(p[t - 2:t + 1]).all() or not acts[t - 1]:
                continue
            v1, v2 = p[t - 1] - p[t - 2], p[t] - p[t - 1]
            v1[0], v2[0] = (v1[0] + 112) % 224 - 112, (v2[0] + 112) % 224 - 112
            kd = DIRS[acts[t - 1] - 1]
            if np.linalg.norm(v1) < 2 or abs(kd @ v1) > 0.3 * np.linalg.norm(v1) or kd @ v2 <= 2:
                continue
            straight = int(np.argmax(DIRS @ (v1 / np.linalg.norm(v1)))) + 1
            rows.append((e, t, int(acts[t - 1]), straight, int(p[t - 1][1] // 32), int(p[t - 1][0] // 32)))
    return [rows[i] for i in np.sort(rng.choice(len(rows), N, replace=False))], len(rows)


@torch.inference_mode()
def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else EXP / "20261204_ap1_pacman_v2" / "run" / "world" / "ckpt_10.pt"
    model, cfg = load_world(path, DEV)
    den, k = model.denoiser, model.denoiser.k_max
    split, out = D.load_split(cfg), {"checkpoint": str(path)}
    for name in ("train", "dev"):
        eps = split[name]
        picked, total = turns(eps, np.random.default_rng(1206))
        rows = []
        for i, (e, t, key, straight, r, c) in enumerate(picked):
            w = WorldSession(model, cfg, eps, e, t, 1206 + i)
            look = torch.as_tensor(D.fixation_prior(np.random.default_rng(i), (1, 1)), device=DEV)
            g = D.gather(eps, [[(e, 1, t, *D.fixation_prior(np.random.default_rng(i), (1,))[0])]])
            frames = torch.as_tensor(g.pop("frames")).to(DEV)
            cells = [rr * 9 + cc for rr in range(max(r - 1, 0), min(r + 2, 9)) for cc in range(max(c - 1, 0), min(c + 2, 9))]
            with T.autocast(DEV, cfg):
                truth = model.perception(frames, T.tensors(g, DEV)["fixation"]).p[0, 0].float()[cells]
                gen = torch.Generator(device=DEV).manual_seed(1206 + i)
                noise = (torch.randn((1, 1, *w.shapes[0]), device=DEV, generator=gen), torch.zeros((1, 1, *w.shapes[1]), device=DEV),
                         torch.randn((1, 1, *w.shapes[2]), device=DEV, generator=gen))
                code = torch.full((1, 1), M.shortcut_code(0, k.bit_length() - 1, k), device=DEV)
                pred = {}
                for kk in (key, straight):
                    a = torch.full((1, 1), kk, device=DEV, dtype=torch.long)
                    b, _ = model.belief(model.belief.tokens(*w.pending, a), w.carry)
                    record = (w.noisy_record if w.noisy else w.record)[:, None]
                    o, _ = den.step(noise, code, a, (model.belief.memory(b[:, -1:]), record), look, w.cache)
                    pred[kk] = o[0][0, 0].float()[cells]
            d_true, d_key = truth - pred[straight], pred[key] - pred[straight]
            rows.append({"episode": e, "t": t, "g": float((d_key * d_true).sum() / d_true.pow(2).sum().clamp_min(1e-8)),
                         "closer": bool((pred[key] - truth).norm() < d_true.norm())})
        out[name] = {"decisive_turns": total, "rows": rows}
        print(name, total, "turns; g", round(float(np.mean([x["g"] for x in rows])), 3), "closer",
              round(float(np.mean([x["closer"] for x in rows])), 3), flush=True)
    a, b = (np.array([x["g"] for x in out[s]["rows"]]) for s in ("train", "dev"))
    rng = np.random.default_rng(0)
    boot = [rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(5000)]
    out["train_minus_dev_g"] = [float(a.mean() - b.mean()), *np.percentile(boot, [2.5, 97.5]).tolist()]
    print("TRAIN - DEV g", [round(x, 3) for x in out["train_minus_dev_g"]], flush=True)
    (HERE / "run" / f"familiar_{path.stem}.json").write_text(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
