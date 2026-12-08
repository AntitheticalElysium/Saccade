"""Inference-only action guidance on CAER's trained null-action branch."""
import argparse
from contextlib import contextmanager
from copy import deepcopy
import importlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from saccade import data as D, model as M

from .checkpoint_audit import REPLAY, RUN, STEERING
from .play import load_reader


class PlayerSupport:
    """Describe where the two sampler branches place their player evidence."""

    def __init__(self, reader, device):
        self.tracker = deepcopy(reader.player).to(device).eval()
        self.matrix = getattr(reader, "matrix", None)
        if self.matrix is not None:
            self.matrix, self.bias = self.matrix.to(device), reader.bias.to(device)

    def __call__(self, cond, null):
        with torch.autocast(cond.device.type, enabled=False):
            p = torch.cat((cond[:, 0], null[:, 0])).float()
            if self.matrix is not None:
                p = p @ self.matrix + self.bias
            logits, _ = self.tracker(p)
            relative = (logits - logits.amax(-1, keepdim=True)).exp()[..., :81]
            a, b = relative.chunk(2, dim=0)
            support = torch.maximum(a, b).reshape(-1, 1, 9, 9)
            support = torch.nn.functional.max_pool2d(support, 3, stride=1, padding=1)
        return support.reshape(-1, 1, 81, 1)


@contextmanager
def guidance(den, weight, first_steps=None, support=None):
    step = den.step
    seen = 0

    def guided_step(x, code, prev_action, memory, fix, cache, keep=None, place=None):
        nonlocal seen
        cond, updated = step(x, code, prev_action, memory, fix, cache, keep, place)
        if isinstance(code, tuple):
            return cond, updated
        seen += 1
        if weight == 1 or first_steps is not None and seen > first_steps:
            return cond, updated
        null, _ = step(x, code, torch.full_like(prev_action, -1), memory, fix, cache, place=place)
        delta = cond[0] - null[0]
        if support is not None:
            delta = delta * support(cond[0], null[0])
        coarse = cond[0] + (weight - 1.) * delta
        return (coarse, *cond[1:]), updated

    with patch.object(den, "step", guided_step):
        yield


def for_sampling(sample, weight, first_steps=None):
    def apply(den, *pos, **kw):
        with guidance(den, weight, first_steps):
            return sample(den, *pos, **kw)
    return apply


@torch.inference_mode()
def compare(checkpoint, label, first_steps=None):
    p4 = STEERING.P4
    api = p4.PANEL
    panel = json.loads((api.HERE / "run/sealed_v4_dev.json").read_text())
    panel["trials"] = panel["trials"][:32]
    api.SHORT.warm_short = p4.warm_short
    read = load_reader(RUN / label / "reader.pt")
    reader = SimpleNamespace(player=STEERING.Tracker(read))
    model, cfg = REPLAY.V4.load(checkpoint, REPLAY.CPU)
    eps = D.load_split(cfg)["dev"]
    out, paired = {}, {}
    sample, coarse = M.sample, api.FIRST.coarse
    for w in (1., 1.5):
        def guided_coarse(model, *pos, **kw):
            with guidance(model.denoiser, w, first_steps):
                return coarse(model, *pos, **kw)

        with patch.object(M, "sample", sample if w == 1. else for_sampling(sample, w, first_steps)), \
             patch.object(api.FIRST, "coarse", coarse if w == 1. else guided_coarse):
            draws, tracks = api.evaluate(panel, model, cfg, eps, reader)
        both = p4.both(panel, tracks)
        out[str(w)] = dict(both=both.sum(1).tolist(), draws=draws)
        paired[w] = both
        print(w, out[str(w)]["both"], flush=True)
    d = (paired[1.5].astype(float) - paired[1.]).mean(0)
    sample = np.random.default_rng(9313).integers(len(d), size=(12000, len(d)))
    out["paired_change"] = [float(d.mean()), *np.quantile(d[sample].mean(1), [.025, .975]).tolist()]
    suffix = f"-first{first_steps}" if first_steps is not None else ""
    (RUN / label / f"action-guidance{suffix}.json").write_text(json.dumps(out, indent=2) + "\n")


@torch.inference_mode()
def held(checkpoint, label):
    h = importlib.import_module("artifacts.experiments.20261206_steering_decision.held_motion")
    p4 = STEERING.P4
    model, cfg = REPLAY.V4.load(checkpoint, REPLAY.CPU)
    eps = D.load_split({"data": {"corpus": "artifacts/pacman_v2", "monitor_fraction": .05}})["final"]
    tracker = STEERING.Tracker(load_reader(RUN / label / "reader.pt"))
    grouped = {}
    for row in json.loads((h.ROOT / "held_panel.json").read_text()):
        grouped.setdefault(row["key"], row)
    rows = list(grouped.values())
    ledger = {(item["key"], item["frame"]): item["values"] for item in
              map(json.loads, (h.ROOT / "captured_engine.jsonl").read_text().splitlines())}
    reversal = [max(r["options"], key=lambda x: x[1])[0] for r in rows]
    values = [ledger[r["key"], r["frame"]] for r in rows]
    origin = np.array([v[direction]["anchor"][:2] for v, direction in zip(values, reversal)])
    outcomes = {
        "reversal": h.S.delta(np.array([v[k]["states"][0][:2] for v, k in zip(values, reversal)]), origin),
        "release": h.S.delta(np.array([v["0"]["states"][0][:2] for v in values]), origin),
    }
    with np.load(h.POS) as p:
        offsets = dict(zip(p["keys"], np.r_[0, np.cumsum(p["lengths"])]))
        prev = p["pos"][[offsets[r["key"]] + r["frame"] - 2 for r in rows]]
    motion = h.S.delta(origin, prev)
    eligible = ((h.S.norm(motion) > 1.5) & (h.S.norm(outcomes["reversal"]) > 1.5)
                & (h.S.aim(motion, outcomes["reversal"]) < -.7))
    draws = {w: {k: [] for k in outcomes} for w in (1., 1.5)}
    for i in range(0, len(rows), 8):
        group = rows[i:i + 8]
        assert all(eps[r["index"]].key == r["key"] for r in group)
        warm = [p4.warm_short(model, cfg, eps, r["index"], r["frame"], 48) for r in group]
        for k in outcomes:
            keys = list(map(int, reversal[i:i+len(group)])) if k == "reversal" else [0] * len(group)
            for w in draws:
                with guidance(model.denoiser, w):
                    vec = [tracker.read(h.FIRST.coarse(model, cfg, warm, keys, seed+i, False))[0].numpy()
                           for seed in (22764, 22771)]
                draws[w][k].append(np.stack(vec))
    out = {}
    for k, true in outcomes.items():
        use = eligible & (h.S.norm(true) > 1.5)
        a = {}
        for w in draws:
            delta = h.S.delta(np.concatenate(draws[w][k], axis=1), origin)
            a[w] = ((np.isfinite(delta).all(-1) & (h.S.norm(delta) >= 1.5)
                     & (h.S.aim(delta, true) >= .85))[:, use]).astype(float)
        diff = (a[1.5] - a[1.]).mean(0)
        bootstrap = np.random.default_rng(4327).integers(len(diff), size=(12000, len(diff)))
        out[k] = dict(roots=len(diff), ordinary=a[1.].sum(1).tolist(), guided=a[1.5].sum(1).tolist(),
                      change=[float(diff.mean()), *np.quantile(diff[bootstrap].mean(1), [.025, .975]).tolist()])
    (RUN / label / "guidance-held.json").write_text(json.dumps(out, indent=2) + "\n")


def rollout(checkpoint, label, first_steps=None, mode=None):
    dest = label + "-guide15" + (f"-first{first_steps}" if first_steps is not None else "")
    directory = RUN / dest
    directory.mkdir(exist_ok=True)
    reader = directory / "reader.pt"
    if not reader.exists():
        reader.symlink_to((RUN / label / "reader.pt").resolve())
    REPLAY.RUN, REPLAY.CPS[dest] = RUN, checkpoint
    for m in (mode,) if mode else ("uniform", "eye20"):
        with patch.object(M, "sample", for_sampling(M.sample, 1.5, first_steps)):
            REPLAY.capture(dest, m)
        REPLAY.score(dest, m)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("label")
    parser.add_argument("--test", choices=("junctions", "held", "rollout"), default="junctions")
    parser.add_argument("--first-steps", type=int)
    parser.add_argument("--mode", choices=("uniform", "eye20"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.test == "junctions":
        compare(args.checkpoint, args.label, args.first_steps)
    elif args.test == "rollout":
        rollout(args.checkpoint, args.label, args.first_steps, args.mode)
    else:
        held(args.checkpoint, args.label)


if __name__ == "__main__":
    main()
