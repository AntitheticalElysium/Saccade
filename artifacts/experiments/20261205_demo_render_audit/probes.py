"""Read UI state from saved AP1-P v2 periphery tokens without loading the world."""

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from saccade import data as D


HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parent / "20261204_ap1_pacman_v2" / "run" / "diagnose"
CORPUS = "artifacts/pacman_v2"
SCORE_DIGITS = 6
PLACE = 10 ** np.arange(SCORE_DIGITS)
GRID = np.arange(81).reshape(9, 9)
READY_REGIONS = {"central": GRID[4:7, 2:7].ravel(), "whole": GRID.ravel()}
HUD = GRID[:2].ravel()


def labels(episodes, offsets, terminal_scores):
    np.testing.assert_array_equal(D.frame_offsets(episodes), offsets)
    rows = [D.episode_fields(ep) for ep in episodes]
    ready = np.concatenate([row["game_state"].numpy() == 1 for row in rows])
    rewards = [row["rewards"].numpy() for row in rows]
    np.testing.assert_array_equal([r.sum() for r in rewards], [terminal_scores[ep.key] for ep in episodes])
    score = np.concatenate([np.r_[0, np.cumsum(r)] for r in rewards])
    change = np.concatenate([np.r_[False, r != 0] for r in rewards])
    return ready, score.astype(np.int64), change


def features(tokens, cells):
    return torch.from_numpy(tokens[:, cells].reshape(len(tokens), -1).astype(np.float32))


def fit(inputs, target, rows, rng, ready=False):
    target = torch.from_numpy(target)
    outputs = 1 if ready else 10 * SCORE_DIGITS
    reader = nn.Sequential(nn.LayerNorm(inputs.shape[1]), nn.Linear(inputs.shape[1], 128),
                           nn.GELU(), nn.Linear(128, outputs))
    opt = torch.optim.AdamW(reader.parameters(), lr=0.001)
    if ready:
        positive, negative = rows[target[rows].numpy()], rows[~target[rows].numpy()]
    for _ in range(1000):
        if ready:
            batch = np.r_[rng.choice(positive, 64), rng.choice(negative, 192)]
            loss = F.binary_cross_entropy_with_logits(reader(inputs[batch]).squeeze(-1), target[batch].float())
        else:
            batch = rng.choice(rows, 256)
            logits = reader(inputs[batch]).reshape(-1, 10)
            loss = F.cross_entropy(logits, target[batch].flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()
    return reader.eval()


@torch.inference_mode()
def predict(reader, tokens, cells):
    return torch.cat([reader(features(tokens[a:a + 1024], cells)) for a in range(0, len(tokens), 1024)]).numpy()


def score_metrics(pred, target, use):
    error = np.abs(pred[use] - target[use])
    return {"n": int(use.sum()), "exact": float((error == 0).mean()), "median_error": float(np.median(error)),
            "mean_error": float(error.mean())}


def event_metrics(mask, starts, expected):
    any_read = mask.any(axis=1)
    consecutive = (mask[:, 1:] & mask[:, :-1]).any(axis=1)
    in_time = np.any(mask & expected, axis=1)
    return {"n": len(mask), "episodes": len(np.unique(starts[:, 0])), "any": int(any_read.sum()),
            "two_consecutive": int(consecutive.sum()), "while_factual_ready": int(in_time.sum())}


def reward_bin_ceiling(episodes):
    saved = torch.load(ARCHIVE.parent / "world" / "ckpt_10.pt", map_location="cpu", weights_only=False, mmap=True)
    values, edges = (saved["model"][f"outcome.{name}"] for name in ("bin_value", "edges"))
    rewards = torch.cat([D.episode_fields(ep)["rewards"] for ep in episodes])
    sym = rewards.sign() * rewards.abs().log1p()
    bins = ((sym - edges[0]) / (edges[-1] - edges[0]) * len(values)).floor().long().clamp(0, len(values) - 1)
    exact = values[bins].round() == rewards
    nonzero = rewards != 0
    mixed = []
    for bin_id in bins.unique():
        counts = rewards[bins == bin_id].unique(return_counts=True)
        if len(counts[0]) > 1:
            mixed.append({"values": counts[0].tolist(), "counts": counts[1].tolist(), "output": float(values[bin_id])})
    return {"n": rewards.numel(), "n_scoring": int(nonzero.sum()), "exact_rounded": float(exact.float().mean()),
            "exact_rounded_scoring": float(exact[nonzero].float().mean()), "mixed_bins": mixed}


def main():
    torch.set_num_threads(2)
    torch.manual_seed(1205)
    rng = np.random.default_rng(1205)
    split = D.load_split({"data": {"corpus": CORPUS, "monitor_fraction": 0.05}})
    terminal_scores = {f"pacman-{row['seed']}": row["score"]
                       for row in json.loads((D.ROOT / CORPUS / "episodes.json").read_text())}
    with np.load(ARCHIVE / "tokens_train.npz") as train, np.load(ARCHIVE / "tokens_dev.npz") as dev:
        tr_off, dv_off = train["offsets"], dev["offsets"]
        tr_ready, tr_score, _ = labels(split["train"][:len(tr_off) - 1], tr_off, terminal_scores)
        dv_ready, dv_score, dv_change = labels(split["dev"], dv_off, terminal_scores)
        tr, dv = train["P"], dev["P"]
    calibration = np.concatenate([np.full(n, i % 5 == 0) for i, n in enumerate(np.diff(tr_off))])
    fit_rows = np.flatnonzero(~calibration)
    with np.load(ARCHIVE / "rollouts.npz") as saved:
        panels = {key: (saved[f"{key}_tokens"], saved[f"{key}_ready"], saved[f"starts_{key}"])
                  for key in ("deaths", "control")}
    report = {"fit_episodes": int((~calibration[tr_off[:-1]]).sum()),
              "calibration_episodes": int(calibration[tr_off[:-1]].sum()), "dev_episodes": len(dv_off) - 1,
              "ready": {}, "rollout": {}, "score": {}}
    for key, (tokens, pixels, starts) in panels.items():
        assert tokens.shape[:2] == pixels.shape and len(pixels) == len(starts)
        ix = dv_off[starts[:, 0], None] + starts[:, 1, None] + np.arange(tokens.shape[1])
        report["rollout"][key] = {"frames": tokens.shape[1], "factual_ready": int(dv_ready[ix].any(axis=1).sum()),
                                  "pixel": event_metrics(pixels, starts, dv_ready[ix])}
    for name, cells in READY_REGIONS.items():
        reader = fit(features(tr, cells), tr_ready, fit_rows, rng, ready=True)
        cal_scores = predict(reader, tr[calibration], cells).ravel()
        threshold = float(np.quantile(cal_scores[~tr_ready[calibration]], 0.995))
        dev_read = predict(reader, dv, cells).ravel() > threshold
        report["ready"][name] = {"threshold": threshold, "positives": int(dv_ready.sum()), "negatives": int((~dv_ready).sum()),
                                 "recall": float(dev_read[dv_ready].mean()), "false_rate": float(dev_read[~dv_ready].mean())}
        for key, (tokens, _, starts) in panels.items():
            ix = dv_off[starts[:, 0], None] + starts[:, 1, None] + np.arange(tokens.shape[1])
            read = predict(reader, tokens.reshape(-1, 81, 16), cells).reshape(tokens.shape[:2]) > threshold
            report["rollout"][key][name] = event_metrics(read, starts, dv_ready[ix])
    reader = fit(features(tr, HUD), tr_score[:, None] // PLACE % 10, fit_rows, rng)
    assert max(tr_score.max(), dv_score.max()) < 10 ** SCORE_DIGITS
    pred = predict(reader, dv, HUD).reshape(-1, SCORE_DIGITS, 10).argmax(axis=2) @ PLACE
    shares = {"nonzero": dv_score != 0, "score_change": dv_change,
              "unseen_score": ~np.isin(dv_score, np.unique(tr_score[fit_rows]))}
    for name, use in shares.items():
        report["score"][name] = score_metrics(pred, dv_score, use)
    report["reward_bin_ceiling"] = reward_bin_ceiling(split["dev"])
    (HERE / "probes.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
