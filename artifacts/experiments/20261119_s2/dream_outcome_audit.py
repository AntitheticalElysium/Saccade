"""Audit the proposed pre-look outcome boundary on frozen P1.5.

Measure outcome information on real frames using probe fits on train episodes
and held-out DEV episodes. Separately price the tolerance in the existing
outcome–health gate using the saved terminal-inclusive rollout bank.
"""

import argparse
import importlib
import json
import os
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from saccade import model as M, train as TR
from saccade.eval import gates as G, s1 as S

HERE = Path(__file__).resolve().parent
S2 = importlib.import_module("artifacts.experiments.20261119_s2.s2")
DEVICE = S2.DEV
SEED = 20261122
EVENTS = ("positive_reward", "negative_reward", "termination")


def event_targets(reward, terminated):
    return torch.stack((reward > 0.5, reward < -0.025, terminated), dim=-1)


@torch.no_grad()
def native_predictions(model, cfg, episodes):
    predictions = {"native_belief_forecast": [], "native_reactive": []}
    for record in episodes:
        source = {k: record[k][1:].to(DEVICE) for k in ("p", "g", "v", "fix", "bp", "reads")}
        perception = M.Percept(source["p"].float(), source["g"].float(), source["v"].float(), source["fix"])
        with TR.autocast(DEVICE, cfg):
            reactive = S.embed(model, perception, source["reads"].float())
            for key, embed in zip(predictions, (None, reactive)):
                hidden = model.outcome.features(source["bp"].float(), embed)
                reward_prob = model.outcome.bin_logp(hidden).exp()
                bins = model.outcome.bin_value
                cont = model.outcome.cont_logit(hidden[:, None, :].expand(-1, len(bins), -1),
                                               bins[None].expand(len(hidden), -1))
                probabilities = torch.stack(((reward_prob[:, bins > 0.5]).sum(-1),
                                             (reward_prob[:, bins < -0.025]).sum(-1),
                                             (reward_prob * torch.sigmoid(-cont.float())).sum(-1)), dim=-1)
                predictions[key].append(probabilities.cpu())
    return {key: torch.cat(values) for key, values in predictions.items()}


def features(episodes):
    coarse, fine, targets = [], [], []
    for record in episodes:
        def get(key):
            return record[key][1:]

        action = F.one_hot(get("prev_action"), num_classes=17).half()
        fix = F.one_hot(get("fix"), num_classes=9).flatten(1).half()
        coarse.append(torch.cat((get("bp"), get("p").flatten(1), get("v"), get("reads"), action), dim=-1))
        fine.append(torch.cat((get("g").flatten(1), fix), dim=-1))
        targets.append(event_targets(get("reward"), get("terminated")))
    return tuple(torch.cat(items) for items in (coarse, fine, targets))


def fit_predict(train, test, crop_visible):
    torch.manual_seed(SEED)
    rng = torch.Generator(device=DEVICE).manual_seed(SEED + 1)
    coarse, fine, labels = (x.to(DEVICE, torch.float32) for x in train)
    test_coarse, test_fine = (x.to(DEVICE, torch.float32) for x in test[:2])

    def normalize(x, z):
        mu, sd = x.mean(0), x.std(0).clamp_min(1e-3)
        return (x - mu) / sd, (z - mu) / sd

    coarse, test_coarse = normalize(coarse, test_coarse)
    fine, test_fine = normalize(fine, test_fine)
    if not crop_visible:
        fine.zero_()
        test_fine.zero_()
    x, z = torch.cat((coarse, fine), dim=-1), torch.cat((test_coarse, test_fine), dim=-1)
    net = nn.Sequential(nn.Linear(x.shape[1], 256), nn.GELU(), nn.Linear(256, 128), nn.GELU(), nn.Linear(128, 3)).to(DEVICE)
    with torch.no_grad():
        net[-1].bias.copy_(labels.mean(0).clamp(1e-5, 1 - 1e-5).logit())
    optimizer = torch.optim.AdamW(net.parameters(), lr=7e-4)
    for _ in range(16):
        ids = torch.randperm(len(x), generator=rng, device=DEVICE)
        for ix in ids.split(1024):
            optimizer.zero_grad(set_to_none=True)
            F.binary_cross_entropy_with_logits(net(x[ix]), labels[ix]).backward()
            optimizer.step()
    with torch.no_grad():
        return torch.cat([net(chunk).sigmoid().cpu() for chunk in z.split(8192)])


def scores(p, y):
    result = {}
    for i, name in enumerate(EVENTS):
        truth, prob = y[:, i].numpy(), np.clip(p[:, i].numpy().astype(float), 1e-9, 1 - 1e-9)
        result[name] = {
            "positives": int(truth.sum()),
            "observed_rate": float(truth.mean()),
            "predicted_rate": float(prob.mean()),
            "average_precision": G.average_precision(truth, prob),
            "brier": float(np.mean((prob - truth) ** 2)),
            "log_loss": float(-np.where(truth, np.log(prob), np.log1p(-prob)).mean()),
        }
    return result


def encode_sample(model, cfg, split, count, seed):
    labels = dict(np.load(S.LABELS / f"s0_{split}_labels.npz"))
    ids = np.sort(np.random.default_rng(seed).choice(len(labels["ep_T"]), count, replace=False))
    episodes = S.encode(model, S2.sublabels(labels, ids), cfg)
    return episodes, ids.tolist()


def real_frame_probes(smoke):
    model, cfg = S2.AI.load(S2.P15)
    model.requires_grad_(False).eval()
    train, ti = encode_sample(model, cfg, "train400", 8 if smoke else 128, SEED)
    test, vi = encode_sample(model, cfg, "dev", 8 if smoke else 160, SEED + 1)
    a, b = features(train), features(test)
    print("encoded transitions", len(a[-1]), len(b[-1]), flush=True)
    predictions = native_predictions(model, cfg, test)
    predictions["before_crop"] = fit_predict(a, b, False)
    predictions["after_crop"] = fit_predict(a, b, True)
    return {"checkpoint": str(S2.P15), "train_episodes": ti, "dev_episodes": vi, "n_train": len(a[-1]), "n_dev": len(b[-1]),
            "metrics": {name: scores(p, b[-1]) for name, p in predictions.items()}}


def health_consistency():
    """Compare the original rounding rule to a quarter-heart residual tolerance."""
    out = {}
    with np.load(HERE / "model.npz") as dream, np.load(HERE / "oracle.npz") as replay:
        sources = {
            "dream_periphery": (dream["m_reward"], dream["m_hud"][..., 0], dream["m_done"]),
            "simulator_periphery": (replay["lab_reward"][:, 8:], replay["rd_hud"][:, 8:, :, 0], replay["lab_done"][:, 8:]),
            "simulator_labels": (replay["lab_reward"][:, 8:], replay["lab_hud"][:, 8:, :, 0], replay["lab_done"][:, 8:]),
        }
        for name, (reward, health, done) in sources.items():
            delta = np.diff(health.astype(np.int16), axis=-1)
            live = np.cumsum(done, axis=-1) - done == 0
            residual = reward - 0.1 * delta
            loose = ~np.isin(np.round(residual), (0, 1))
            strict = np.abs(residual - np.round(residual)) > 0.025
            cohorts = {"all": live, "step_one": live & (np.arange(live.shape[-1]) == 0),
                       "health_drop": live & (delta < 0), "positive_reward": live & (reward > 0.5)}
            out[name] = {group: {"n": int(mask.sum()), "loose_mismatch": float(loose[mask].mean()),
                                 "strict_mismatch": float(strict[mask].mean())} for group, mask in cohorts.items()}
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--saved-only", action="store_true")
    parser.add_argument("--out", type=Path, default=Path(__file__).with_suffix(".json"))
    args = parser.parse_args()
    torch.set_float32_matmul_precision("highest")
    data = {"seed": SEED, "health_consistency": health_consistency()}
    if not args.saved_only:
        data["recorded_frames"] = real_frame_probes(args.smoke)
    args.out.write_text(json.dumps(data, indent=2) + "\n")
    print("results", args.out, flush=True)


if __name__ == "__main__":
    main()
