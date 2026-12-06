"""Is the turn decided by what the world sees? On real v2 tokens (the world test's cache: TRAIN 88 games, DEV 167),
frames where Pac-Man is moving and the key held on the step into frame t is perpendicular to his motion: does he turn
on that step? Probes trained on TRAIN, scored on DEV:
- tokens: the 81 x 16 periphery tokens of frames t-1 and t-2 and the key (what the denoiser sees, minus older history)
- oracle: Pac-Man's exact positions at t-1 and t-2 (corpus positions, the tracker's labels) and the key, with the maze
  geometry known (its weights see absolute position): the information ceiling of position + key
- base: the key and his motion only (no position): how much the turn depends on where he is
CPU. PYTHONPATH=. .venv/bin/python -m artifacts.experiments.20261206_steering_culprit.info_probe"""
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from saccade import data as D

HERE = Path(__file__).resolve().parent
DIAG = HERE.parent / "20261204_ap1_pacman_v2" / "run" / "diagnose"
DIRS = np.array([[0, -1], [-1, 0], [0, 1], [1, 0]], float)                 # keys 1..4: up, left, down, right


def sites(split):
    """(token rows of t-1 and t-2, key one-hot, motion, positions, label) at the decision frames of a split."""
    z = np.load(DIAG / f"tokens_{split}.npz")
    P, pos, off = z["P"], z["pos"], z["offsets"]
    eps = D.load_split({"data": {"corpus": "artifacts/pacman_v2", "monitor_fraction": .05}})[split][:len(off) - 1]
    rows = []
    for e, ep in enumerate(eps):
        acts, gs = D.episode_fields(ep)["actions_taken"].numpy(), D.episode_fields(ep)["game_state"].numpy()
        o, n = off[e], ep.T + 1
        p = pos[o:o + n]
        for t in range(2, n):
            if not (gs[t - 2:t + 1] == 0).all() or not np.isfinite(p[t - 2:t + 1]).all():
                continue
            key = int(acts[t - 1])
            v1, v2 = p[t - 1] - p[t - 2], p[t] - p[t - 1]
            v1[0], v2[0] = (v1[0] + 112) % 224 - 112, (v2[0] + 112) % 224 - 112
            if key == 0 or np.linalg.norm(v1) < 2:
                continue
            kd = DIRS[key - 1]
            if abs(kd @ v1) > 0.3 * np.linalg.norm(v1):                     # key along the motion (same or reverse)
                continue
            turned = float(kd @ v2) > 2
            rows.append((o + t - 1, o + t - 2, key, v1 / np.linalg.norm(v1), p[t - 1], p[t - 2], turned))
    idx1, idx2, key, mot, p1, p2, y = map(np.array, zip(*rows))
    return P, idx1, idx2, key, mot, p1, p2, y


def fit(x_tr, y_tr, x_te, y_te, hidden=256, steps=3000, seed=1206):
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(x_tr.shape[1], hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 1))
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
    xt, yt = torch.as_tensor(x_tr).float(), torch.as_tensor(y_tr).float()
    rng = np.random.default_rng(seed)
    for _ in range(steps):
        i = rng.integers(len(xt), size=512)
        loss = nn.functional.binary_cross_entropy_with_logits(net(xt[i])[:, 0], yt[i])
        opt.zero_grad(), loss.backward(), opt.step()
    with torch.no_grad():
        pr = torch.sigmoid(net(torch.as_tensor(x_te).float())[:, 0]).numpy()
    acc = float(((pr > .5) == y_te).mean())
    ll = float(-np.mean(y_te * np.log(pr + 1e-6) + (1 - y_te) * np.log(1 - pr + 1e-6)))
    return {"accuracy": acc, "log_loss": ll, "turn_rate": float(y_te.mean()),
            "p_turn_when_turned": float(pr[y_te == 1].mean()), "p_turn_when_straight": float(pr[y_te == 0].mean())}


def main():
    torch.set_num_threads(6)
    tr, te = sites("train"), sites("dev")
    def feats(s, kind):
        P, i1, i2, key, mot, p1, p2, _ = s
        k1h = np.eye(5)[key]
        if kind == "tokens":
            return np.concatenate([P[i1].reshape(len(i1), -1), P[i2].reshape(len(i2), -1), k1h], 1).astype(np.float32)
        if kind == "oracle":
            return np.concatenate([p1 / 288, p2 / 288, (p1 % 8) / 8, k1h, mot], 1).astype(np.float32)
        return np.concatenate([k1h, mot], 1).astype(np.float32)
    out = {"sites": {"train": int(len(tr[-1])), "dev": int(len(te[-1]))}}
    for kind in ("base", "oracle", "tokens"):
        out[kind] = fit(feats(tr, kind), tr[-1], feats(te, kind), te[-1])
        print(kind, out[kind], flush=True)
    (HERE / "run" / "info_probe.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
