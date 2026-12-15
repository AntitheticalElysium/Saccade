"""Check whether a causal learned pellet readout can reduce display flicker faithfully."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from saccade import data as D, train as T
from artifacts.pacman_display.readers import pellet_sites

from .checkpoint_audit import RUN
from .play import load_reader
from .temporal import REFIT, HISTORY, history_windows, mapped


@torch.inference_mode()
def observations(reader, tokens):
    z = mapped(reader, torch.as_tensor(tokens).float())
    xy = torch.zeros(len(z), 2)
    pellet, *_ = reader.detail(z, xy)
    ci, slots, dots = pellet_sites()
    logits = pellet[:, ci, slots].log_softmax(-1)
    raw_class = logits.argmax(-1)
    confidence = logits.exp().max(-1).values
    tiny, power, *_ = reader.detail_thresholds
    kind = torch.ones(len(ci), dtype=torch.long)
    kind[dots:] = 2
    threshold = torch.full((len(ci),), float(tiny))
    threshold[dots:] = float(power)
    raw = (raw_class == kind) & (confidence >= threshold)
    col = torch.arange(len(ci))
    features = torch.stack((logits[..., 0], logits[:, col, kind], logits[:, col, 3-kind]), -1).clamp(-20)
    return features, raw


def temporal_input(scores, mode):
    if mode == "current":
        h = scores[:, None].expand(-1, HISTORY, -1, -1)
    else:
        h = history_windows(scores)
    return h.permute(0, 2, 1, 3).flatten(2)


def target(frames):
    return torch.from_numpy(np.stack([REFIT.P.PIXELS.J.pellet_states(f) for f in frames]))


@torch.inference_mode()
def encoded(encoder, eps, i, start, length):
    rgb = D.frames_of(eps[i], start, start+length-1)
    z = torch.cat([encoder.periphery(x)[0] for x in torch.from_numpy(rgb).split(32)])
    return z, target(rgb)


def fit(reader, encoder, eps):
    rng = np.random.default_rng(8451)
    legal = [i for i,e in enumerate(eps) if e.T > 120]
    train = []
    for i in rng.permutation(legal)[:48]:
        t = int(rng.integers(32, eps[i].T - 35))
        z, y = encoded(encoder, eps, int(i), t, 32)
        f, _ = observations(reader, z)
        train.append((f, y))
    out = {}
    for name in ("current", "causal"):
        X = torch.cat([temporal_input(scores, name) for scores, _ in train]).flatten(0, 1)
        Y = torch.cat([y for _, y in train]).flatten()
        present = Y >= 0
        X, Y = X[present].clone(), (Y[present] > 0).float()
        torch.manual_seed(1168)
        g = torch.Generator().manual_seed(65177)
        model = nn.Sequential(nn.Linear(X.shape[-1], 32), nn.GELU(), nn.Linear(32, 1))
        opt = torch.optim.AdamW(model.parameters(), lr=.002)
        for _ in range(400):
            rows = torch.randint(len(X), (512,), generator=g)
            loss = F.binary_cross_entropy_with_logits(model(X[rows]).squeeze(-1), Y[rows])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        out[name] = model.eval().requires_grad_(False)
    return out


def readings(label, reader, encoder, eps, models, mode):
    source = RUN / label
    path = "uniform" if mode == "real" else mode
    raw = json.loads((source / (path + ".json")).read_text())
    result = {k: {} for k in ("raw", *models)}
    for i, row in enumerate(raw["rows"]):
        ep, start, n = row["index"], row["prefix"], row["frames"]
        raw_tokens, truth = encoded(encoder, eps, ep, start, n)
        if mode != "real":
            with np.load(source / f"{path}-{i}.npz") as tape:
                raw_tokens = torch.from_numpy(tape["periphery"])
        features, baseline = observations(reader, raw_tokens)
        traces = {"raw": baseline}
        for k, model in models.items():
            traces[k] = model(temporal_input(features, k)).squeeze(-1) > 0
        level = D.episode_fields(eps[ep])["level"][start:start+n]
        same = level[1:] == level[:-1]
        # Scores against observed sites only. The return count does not use reference positions.
        valid = truth >= 0
        eaten = (truth[:-1] == 1) & (truth[1:] == 0) & same[:, None]
        previous_visible = torch.where(valid, torch.arange(n)[:, None], -1).cummax(0).values[:-1]
        previous_value = truth.gather(0, previous_visible.clamp_min(0))
        known_transition = ((previous_value == 1) & (truth[1:] == 0) & (previous_visible >= 0)
                            & (level[previous_visible.clamp_min(0)] == level[1:, None]))
        for arm, pred in traces.items():
            returned = (pred[1:] & ~pred[:-1]) & same[:, None]
            q = dict(known_sites=valid.sum(), misses=(~pred & (truth > 0)).sum(),
                     false=(pred & (truth == 0)).sum(),
                     returned=returned.sum(), transitions=same.sum(),
                     removed=eaten.sum(), exact_removal=(pred[:-1] & ~pred[1:] & eaten).sum(),
                     known_removals=known_transition.sum(),
                     absent_on_reveal=(~pred[1:] & known_transition).sum(),
                     present_before_removal=(pred.gather(0, previous_visible.clamp_min(0)) & known_transition).sum())
            for k, v in q.items():
                result[arm][k] = result[arm].get(k, 0) + int(v)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("label")
    args = ap.parse_args()
    torch.set_num_threads(2)
    reader = load_reader(RUN / args.label / "reader.pt")
    if reader.world_sha256 != T.file_sha256(args.checkpoint):
        raise ValueError("Reader does not match the checkpoint")
    encoder, cfg = REFIT.frozen_encoder(args.checkpoint)
    splits = D.load_split(cfg)
    models = fit(reader, encoder, splits["train"])
    with torch.inference_mode():
        audit = {m: readings(args.label, reader, encoder, splits["dev"], models, m)
                 for m in ("real", "uniform", "eye20")}
    (RUN / args.label / "pellets.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(audit, flush=True)


if __name__ == "__main__":
    main()
