"""Test calibrated temporal association of low-confidence named-ghost evidence."""
import argparse
import json

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from saccade import data as D
from artifacts.pacman_display.readers import ghost_read

from .native_fit import SOURCE
from .play import load_reader
from .reader_audit import G, saved_dreams, score
from .temporal import REFIT, RUN, history_windows, mapped

BASE = REFIT.HERE.parent / "20261207_display_bundle/run/v4_ckpt10"


def transition():
    """Estimate a separate cell/absence transition distribution for each named actor."""
    with np.load(BASE / "ghost_labels_fit.npz") as labels:
        xy, indexes = labels["named"], labels["episodes"]
    episodes = D.load_split(G.CFG)["train"]
    n = [episodes[i].T + 1 for i in indexes]
    cells = torch.from_numpy(np.where(np.isfinite(xy[..., 0]),
                                     (xy[..., 1] // 32).clip(0, 8) * 9 + (xy[..., 0] // 32).clip(0, 8),
                                     81).astype(np.int64))
    assert sum(n) == len(cells)
    by_actor = []
    for k in range(4):
        counts = torch.zeros((82, 82), dtype=torch.float32)
        for path in cells[:, k].split(n):
            counts += torch.bincount(path[:-1]*82 + path[1:], minlength=82*82).view(82, 82)
        destination = counts.sum(0) + 1
        # Smooth unseen source cells with the observed destination distribution.
        counts += 5 * destination[None] / destination.sum()
        by_actor.append(counts / counts.sum(-1, keepdim=True))
    return torch.stack(by_actor)


class Association(nn.Module):
    def __init__(self, links, causal):
        super().__init__()
        self.register_buffer("links", links)
        self.temperature = nn.Parameter(torch.zeros(4))
        self.absence = nn.Parameter(torch.zeros(4))
        self.temporal = nn.Parameter(torch.zeros(4), requires_grad=causal)

    def forward(self, tape):
        evidence = tape.float() * self.temperature.exp()[None, None, :, None]
        delta = F.pad(self.absence[None, None, :, None], (81, 0))
        output = []
        for frame in (evidence + delta).unbind(1):
            if output:
                prior = torch.einsum("bgc,gcd->bgd", output[-1].exp(), self.links)
                frame = frame + self.temporal.tanh()[None, :, None] * prior.clamp_min(1e-6).log()
            output.append(frame.log_softmax(-1))
        return torch.stack(output, 1)


def emissions(reader, p):
    shape = p.shape[:-2]
    with torch.no_grad():
        values = [reader.ghosts(x) for x in mapped(reader, p.reshape(-1, 81, 16)).split(32)]
    return [torch.cat(a).reshape(*shape, *a[0].shape[1:]) for a in zip(*values)]


def fit(reader, training, links):
    h = torch.stack([r["dream"] for r in training])
    logits = emissions(reader, h)[0]
    coords = np.concatenate([r["points"].numpy() for r in training])[:, 1:]
    targets = G.targets(coords, np.full_like(coords, np.nan))[0]
    result = {}
    for name in ("calibrated", "associated"):
        net = Association(links, name == "associated")
        opt = torch.optim.AdamW(net.parameters(), lr=.03, weight_decay=.05)
        for _ in range(110):
            z = net(logits)[:, -1].flatten(0, 1)
            loss = F.nll_loss(z, targets.flatten())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        result[name] = net.eval().requires_grad_(False)
    return result


@torch.inference_mode()
def match_false_positives(reader, training, net):
    """Set thresholds using TRAIN only, matching the raw probe's false-visible counts."""
    seq = torch.stack([r["dream"] for r in training])
    logits, offsets, heat, heat_off = [x[:, -1] for x in emissions(reader, seq)]
    raw, _ = ghost_read((logits, offsets, heat, heat_off), reader.ghost_thresholds[:4],
                        float(reader.ghost_thresholds[4]))
    absent = torch.cat([r["points"] for r in training])[:, 1:, 0].isnan()
    bound = (raw[..., 0].isfinite() & absent).sum(0)
    posterior = net(emissions(reader, seq)[0])[:, -1]
    values, classes = posterior.exp().max(-1)
    cuts = []
    for k in range(4):
        negative = values[:, k][absent[:, k] & (classes[:, k] != 81)].sort(descending=True).values
        excess = int(bound[k])
        threshold = torch.nextafter(negative[excess], torch.tensor(float("inf"))) if excess < len(negative) else 0.
        cuts.append(float(threshold))
    return torch.tensor(cuts)


@torch.inference_mode()
def predictions(reader, p, nets, limits, last_only=False):
    raw = p[:, -1] if last_only else p[0]
    reads = reader.read(raw)
    values = emissions(reader, p)
    result = {"raw": reads}
    for name, net in nets.items():
        posterior = net(values[0])
        head = [posterior, *values[1:]]
        head = [v[:, -1] if last_only else v[0] for v in head]
        actor, _ = ghost_read(head, 0., float(reader.ghost_thresholds[4]))
        result[name] = [{**state, "ghosts": [xy.tolist() if xy.isfinite().all() else None for xy in row]}
                        for state, row in zip(reads, actor)]
    # Recompute from a fresh four-frame history to avoid indefinite persistence.
    for name, threshold in limits.items():
        logits, offsets, heat, heat_offsets = values
        h = logits if last_only else history_windows(logits[0])
        posterior = nets[name](h)[:, -1]
        evidence = [posterior, *[v[:, -1] if last_only else v[0] for v in (offsets, heat, heat_offsets)]]
        actor, _ = ghost_read(evidence, threshold, float(reader.ghost_thresholds[4]))
        result[name + "_bounded"] = [{**state, "ghosts": [xy.tolist() if xy.isfinite().all() else None for xy in row]}
                                     for state, row in zip(reads, actor)]
    return result


@torch.inference_mode()
def audit(reader, label, config, nets, limits):
    saved = torch.load(RUN / f"{label}-one-step.pt", map_location="cpu", weights_only=True)
    results = dict(one_step={}, tapes={})
    for phase, rows in saved.items():
        pred = predictions(reader, torch.stack([r["dream"] for r in rows]), nets, limits, last_only=True)
        stats = results["one_step"][phase] = {name: {} for name in pred}
        for name, guess in pred.items():
            for row, est in zip(rows, guess):
                score({**row, "points": row["points"].numpy(), "scared": row["scared"].numpy()}, [est], stats[name])
    for mode in ("uniform", "eye20"):
        counts = results["tapes"][mode] = {}
        for row in saved_dreams(label, mode, D.load_split(config)["dev"]):
            x = torch.cat([row["initial"][None], row["p"]])
            for name, pred in predictions(reader, x[None], nets, limits).items():
                score(row, pred[1:], counts.setdefault(name, {}))
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--label", default="step2500")
    a = p.parse_args()
    torch.set_num_threads(2)
    reader = load_reader(REFIT.HERE / "run" / a.label / "reader.pt")
    native = torch.load(RUN / f"{a.label}-one-step-train.pt", map_location="cpu", weights_only=True)
    links = transition()
    train = [r for cohort in native.values() for r in cohort]
    nets = fit(reader, train, links)
    limits = {name: match_false_positives(reader, train, net) for name, net in nets.items()}
    q = torch.load(SOURCE.CPS[a.label], map_location="cpu", weights_only=False, mmap=True)
    results = audit(reader, a.label, q["cfg"], nets, limits)
    results["temporal_weight"] = nets["associated"].temporal.tanh().tolist()
    results["matched_train_thresholds"] = {name: value.tolist() for name, value in limits.items()}
    (RUN / f"{a.label}-association.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
