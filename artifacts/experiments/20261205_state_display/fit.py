"""Train only the optional state readout. Run from the repository root on CPU."""

import argparse
import importlib
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from saccade import data as D, model as M, train as T
from artifacts.pacman_display.readers import (ACTORS, ARCHIVE, HEAT, LIVES, V2_WORLD, StateHeads,
                                          ThreatLocations, actor_peaks, tracker_class)
from artifacts.pacman_display.state import GRID, PHASES, SIZE


HERE = Path(__file__).resolve().parent
J = importlib.import_module("artifacts.experiments.20261204_ap1p_world_test.judge")
COLORS = ("blinky", "pinky", "inky", "clyde", "scared")
PELLET_GROUP = ((J.PELLETS[:, 0] * J.TILE + J.SPOT[0]) // 32 * GRID +
                (J.PAD + J.PELLETS[:, 1] * J.TILE + J.SPOT[1]) // 32)
PELLET_CAPACITY = np.bincount(PELLET_GROUP, minlength=81).clip(1)


def terrain(frame):
    blue = J.near(frame, (16, 16, 128), 24)
    blue[:24] = False
    blue[272:] = False
    return (blue.reshape(GRID, 32, GRID, 32).mean(axis=(1, 3)) * 3).clip(0, 1)


def label(frame):
    x = frame[24:272, J.PAD:J.PAD + 224]
    heat = np.zeros((len(ACTORS), HEAT, HEAT), bool)
    normal = np.full((len(ACTORS) - 1, 2), np.nan)
    for i, name in enumerate(COLORS):
        blobs = J.blobs(J.near(x, J.COLOURS[name], J.TOL[name]), J.MIN_AREA[name], J.PAD, 24)
        for cx, cy, _ in sorted(blobs, key=lambda q: -q[-1])[:4 if i == len(COLORS) - 1 else 1]:
            heat[i, int(cy * HEAT / SIZE), int(cx * HEAT / SIZE)] = True
            if i < len(normal):
                normal[i] = cx, cy
    pellets = np.bincount(PELLET_GROUP, weights=J.pellet_states(frame) == 1, minlength=81) / PELLET_CAPACITY
    p = J.pacman(frame)
    return heat, np.stack((terrain(frame), pellets.reshape(GRID, GRID))), (np.nan, np.nan) if p is None else p[:2], normal


@torch.inference_mode()
def panel(episodes, split, rng, encoder):
    with np.load(ARCHIVE / f"tokens_{split}.npz") as cached:
        offsets = cached["offsets"]
        episodes = episodes[:len(offsets) - 1]
        np.testing.assert_array_equal(D.frame_offsets(episodes), offsets)
        archive = cached["P"] if encoder is None else None
        out = {k: [] for k in ("p", "heat", "field", "player", "threats", "phase", "lives", "episode")}
        game_ids = range(len(episodes)) if split == "train" else rng.choice(len(episodes), 32, replace=False)
        for i in game_ids:
            ep = episodes[i]
            fields = D.episode_fields(ep)
            phase = fields["game_state"].numpy()
            index = [np.sort(rng.choice(ep.T + 1, min(ep.T + 1, 96), replace=False))]
            if split == "train":
                for k in range(1, len(PHASES)):
                    rare = np.flatnonzero(phase == k)
                    index.append(rng.choice(rare, min(24, len(rare)), replace=False))
            ids = np.unique(np.concatenate(index))
            frames = np.stack([D.frames_of(ep, t, t)[0] for t in ids])
            heat, field, player, normal = map(np.stack, zip(*(label(frame) for frame in frames)))
            tokens = archive[offsets[i] + ids] if archive is not None else encoder.periphery(torch.from_numpy(frames))[0].half().numpy()
            for key, value in zip(out, (tokens, heat, field, player, normal, phase[ids], fields["lives"].numpy()[ids],
                                        np.full(len(ids), i))):
                out[key].append(value)
    return {k: torch.from_numpy(np.concatenate(v)) for k, v in out.items()}


def target(positions):
    visible = torch.isfinite(positions[:, 0])
    safe = positions.nan_to_num().clamp(0, 287.9) / 32
    xy = safe.long()
    cell = (xy[:, 1] * 9 + xy[:, 0]).long()
    return torch.where(visible, cell, 81), safe - xy, visible


def fit_player(head, train, ids, rng):
    optim = torch.optim.AdamW(head.parameters(), lr=1e-3)
    for _ in range(1600):
        batch = rng.choice(ids, 96)
        cls, off, visible = target(train["player"][batch].float())
        logits, locations = head(train["p"][batch].float())
        error = (locations[torch.arange(len(batch)), cls.clamp(max=80)] - off).square().sum(-1)
        loss = F.cross_entropy(logits, cls) + 10 * (error * visible).mean()
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()


def fit_heads(m, tr, ids, rng):
    optim = torch.optim.AdamW(m.parameters(), lr=1e-3)
    for _ in range(1200):
        batch = rng.choice(ids, 48)
        logits, field, status = m(tr["p"][batch].float())
        phase, lives = status.split((len(PHASES), LIVES), -1)
        has = tr["heat"][batch]
        part = F.binary_cross_entropy_with_logits(logits, has.float(), reduction="none")
        positive = part.masked_fill(~has, 0).sum() / has.sum().clamp_min(1)
        negative = (part.masked_fill(has, 0) * logits.detach().sigmoid().square()).mean()
        loss = (positive / 4 + 4 * negative + 2 * F.l1_loss(field.sigmoid(), tr["field"][batch].float())
                + .2 * F.cross_entropy(phase, tr["phase"][batch].long())
                + .2 * F.cross_entropy(lives, tr["lives"][batch].long()))
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()


def fit_threats(m, tr, ids, rng):
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    for _ in range(1600):
        batch = rng.choice(ids, 64)
        n = len(ACTORS) - 1
        cls, off, visible = target(tr["threats"][batch].float().reshape(-1, 2))
        logits, xy = m(tr["p"][batch].float())
        local = xy.reshape(-1, 81, 2)[torch.arange(len(batch) * n), cls.clamp(max=80)]
        loss = F.cross_entropy(logits.flatten(0, 1), cls) + 10 * ((local - off).square().sum(-1) * visible).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()


@torch.inference_mode()
def positions(m, tokens):
    return tuple(torch.cat(z) for z in zip(*(m.read(batch.float()) for batch in tokens.split(128))))


def position_stats(xy, confidence, truth, threshold):
    shown = (confidence >= threshold) & torch.isfinite(xy[..., 0])
    actual = torch.isfinite(truth[..., 0])
    match = ((xy - truth).norm(dim=-1) <= 8) & shown
    precision = match.sum(0) / shown.sum(0).clamp_min(1)
    recall = match.sum(0) / actual.sum(0).clamp_min(1)
    false = (shown & ~actual).sum(0) / (~actual).sum(0).clamp_min(1)
    return precision, recall, false


def location_threshold(xy, confidence, truth):
    trials = torch.linspace(0, .995, 101)
    scores = []
    for t in trials:
        precision, recall, _ = position_stats(xy, confidence, truth, t)
        scores.append(1.25 * precision * recall / (.25 * precision + recall).clamp_min(1e-6))
    return trials[torch.stack(scores).argmax(0)]


def heat_position_stats(heads, data, thresholds):
    logit, _, _ = read(heads, data, np.arange(len(data["p"])))
    peaks = actor_peaks(logit, thresholds)[:, :-1].flatten(-2)
    cell = peaks.float().argmax(-1)
    xy = (torch.stack((cell % HEAT, cell // HEAT), -1) + .5) * SIZE / HEAT
    xy[~peaks.any(-1)] = float("nan")
    return position_stats(xy, xy[..., 0].isfinite().float(), data["threats"], .5)


@torch.inference_mode()
def read(m, data, rows):
    return tuple(torch.cat(z) for z in zip(*(m(data["p"][batch].float()) for batch in np.array_split(rows, 1 + len(rows) // 128))))


@torch.inference_mode()
def calibrate(m, tr, rows):
    logit, _, status = read(m, tr, rows)
    actual = tr["heat"][rows]
    near = F.max_pool2d(actual.float(), 3, 1, 1).bool()
    scores = []
    for t in torch.linspace(.30, .99, 24):
        pred = actor_peaks(logit, t.expand(len(ACTORS)))
        good = (pred & near).sum((0, 2, 3))
        found = (F.max_pool2d(pred.float(), 3, 1, 1).bool() & actual).sum((0, 2, 3))
        precision = good / pred.sum((0, 2, 3)).clamp_min(1)
        recall = found / actual.sum((0, 2, 3)).clamp_min(1)
        scores.append(2 * precision * recall / (precision + recall).clamp_min(1e-6))
    search = torch.linspace(.30, .99, 24)
    actor = search[torch.stack(scores).argmax(0)]
    heads = status.split((len(PHASES), LIVES), -1)
    thresholds = []
    for name, head in zip(("phase", "lives"), heads):
        prob, pred = head.softmax(-1).max(-1)
        good = pred == tr[name][rows]
        threshold = .99
        for t in search:
            use = prob >= t
            if int(use.sum()) >= 50 and good[use].float().mean() >= .97:
                threshold = float(t)
                break
        thresholds.append(threshold)
    return actor, torch.tensor(thresholds)


@torch.inference_mode()
def evaluate(head, player, dv, actor_thresholds, status_thresholds):
    logit, field, status = read(head, dv, np.arange(len(dv["p"])))
    actual = dv["heat"]
    pred = actor_peaks(logit, actor_thresholds)
    near_actual = F.max_pool2d(actual.float(), 3, 1, 1).bool()
    near_pred = F.max_pool2d(pred.float(), 3, 1, 1).bool()
    heat = {}
    for i, name in enumerate(ACTORS):
        heat[name] = dict(truth=int(actual[:, i].sum()), shown=int(pred[:, i].sum()),
                          precision=float((pred & near_actual)[:, i].sum() / pred[:, i].sum().clamp_min(1)),
                          recall=float((actual & near_pred)[:, i].sum() / actual[:, i].sum().clamp_min(1)))
    xy = torch.cat([player.read(p.float())[0] for p in dv["p"].split(256)])
    shown, visible = xy[:, 0].isfinite(), dv["player"][:, 0].isfinite()
    err = (xy - dv["player"]).norm(dim=-1)
    out = dict(frames=len(xy), actors_neighboring_bin=heat,
               player_within_8px=float((err[visible] <= 8).float().mean()),
               player_false_positive=float(shown[~visible].float().mean()),
               field_mae=(field.sigmoid() - dv["field"]).abs().mean((0, 2, 3)).tolist())
    for k, prediction, threshold in zip(("phase", "lives"), status.split((len(PHASES), LIVES), -1), status_thresholds):
        prob, result = prediction.softmax(-1).max(-1)
        use = prob >= threshold
        out[k] = dict(coverage=float(use.float().mean()), exact_when_shown=float((result == dv[k])[use].float().mean()))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", type=Path, default=V2_WORLD)
    ap.add_argument("--out", type=Path, default=HERE / "run" / "display.pt")
    ap.add_argument("--refine", type=Path, help="Fit independent position-or-absence readers over an existing display bundle")
    args = ap.parse_args()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.manual_seed(1205)
    rng = np.random.default_rng(1205)
    t0 = perf_counter()
    source = torch.load(args.checkpoint, map_location="cpu", weights_only=False, mmap=True)
    is_v2 = args.checkpoint.resolve() == V2_WORLD
    encoder = None
    if not is_v2:
        encoder = M.Perception(source["cfg"]).eval()
        encoder.load_state_dict({k.removeprefix("perception."): v for k, v in source["model"].items() if k.startswith("perception.")})
    split = D.load_split(source["cfg"])
    tr = panel(split["train"], "train", rng, encoder)
    dv = panel(split["dev"], "dev", rng, encoder)
    assert all(0 <= x.min() and x.max() < limit for d in (tr, dv) for x, limit in
               ((d["phase"], len(PHASES)), (d["lives"], LIVES)))
    ids = np.flatnonzero(tr["episode"].numpy() % 5 != 0)
    cal = np.flatnonzero(tr["episode"].numpy() % 5 == 0)
    print(f"Loaded {len(ids)} fit, {len(cal)} calibration and {len(dv['p'])} DEV frames", flush=True)
    heads, player = StateHeads(), tracker_class()()
    if args.refine:
        base = torch.load(args.refine, map_location="cpu", weights_only=True)
        player.load_state_dict(base["player"])
        heads.load_state_dict(base["heads"])
    elif is_v2:
        player.load_state_dict(torch.load(ARCHIVE / "readers.pt", map_location="cpu", weights_only=True)["tracker"])
    else:
        fit_player(player, tr, ids, rng)
    if not args.refine:
        fit_heads(heads, tr, ids, rng)
    actor, status = calibrate(heads.eval(), tr, cal)
    metrics = evaluate(heads, player.eval(), dv, actor, status)
    identity = T.file_sha256(args.checkpoint)
    if args.refine and base["world_sha256"] != identity:
        raise ValueError("Refinement must use the checkpoint the state head was fitted on")
    threats = ThreatLocations()
    fit_threats(threats, tr, ids, rng)
    xy, pr = positions(threats.eval(), tr["p"][cal])
    threshold = location_threshold(xy, pr, tr["threats"][cal])
    pc = location_threshold(*positions(player, tr["p"][cal]), tr["player"][cal]).item()
    old = heat_position_stats(heads, dv, actor)
    new = position_stats(*positions(threats, dv["p"]), dv["threats"], threshold)
    for name, stats in (("heat", old), ("location", new),
                        ("player_calibrated", position_stats(*positions(player, dv["p"]), dv["player"], pc))):
        metrics[name] = dict(zip(("precision", "recall", "absent_false_rate"), (v.tolist() for v in stats)))
    metrics["player_threshold"] = pc
    metrics.update(fit_frames=len(ids), calibration_frames=len(cal), seconds=perf_counter() - t0,
                   world_sha256=identity, actor_thresholds=actor.tolist(), status_thresholds=status.tolist())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temp = args.out.with_suffix(".tmp")
    torch.save(dict(heads=heads.state_dict(), player=player.state_dict(), actor_thresholds=actor,
                    status_thresholds=status, world_sha256=identity, threats=threats.state_dict(),
                    location_thresholds=threshold, player_threshold=pc), temp)
    temp.replace(args.out)
    args.out.with_suffix(".json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
