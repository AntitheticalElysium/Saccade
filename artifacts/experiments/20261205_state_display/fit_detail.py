"""Fit and qualify a separately bundled detailed readout on factual v2 tokens."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from saccade import data as D
from artifacts.pacman_display.detail import CELL, SLOTS, SUBDIVISIONS, DetailHeads, bonus_position
from artifacts.pacman_display.readers import ARCHIVE, StateReader

from .fit import J, positions, target


HERE = Path(__file__).resolve().parent / "run"
EPS = {"data": {"corpus": "artifacts/pacman_v2", "monitor_fraction": .05}}
PELLET_RC = J.PELLETS * J.TILE + np.array([J.SPOT[0], J.PAD + J.SPOT[1]])
GROUP = PELLET_RC // CELL
FINE = (PELLET_RC % CELL) // (CELL // SUBDIVISIONS)
PELLET_CELL = GROUP[:, 0] * 9 + GROUP[:, 1]
PELLET_SLOT = FINE[:, 0] * SUBDIVISIONS + FINE[:, 1]
PELLET_CLASSES = np.r_[np.ones(len(J.DOTS), dtype=np.int8), np.full(len(J.ENERGIZERS), 2, dtype=np.int8)]


def image_hash(image):
    value = 2166136261
    for byte in image[24:272, 32:256].tobytes():
        value = ((value ^ byte) * 16777619) & 0xffffffff
    return value


def verify(episode, tape):
    field = D.episode_fields(episode)
    expected = np.column_stack((np.r_[0, field["actions_taken"]], np.r_[0, field["rewards"].double().cumsum(0)],
                               field["lives"], field["level"], field["game_state"]))
    motion = np.array(tape["values"])
    if motion.shape != (len(expected), 8):
        return None
    if not np.array_equal(motion[:, :5], expected):
        return None
    for t, wanted in tape["hashes"].items():
        if image_hash(D.frames_of(episode, int(t), int(t))[0]) != wanted:
            return None
    return motion


def pellets(frame):
    seen = J.pellet_states(frame)
    fine = np.zeros((81, SLOTS), dtype=np.int8)
    fine[PELLET_CELL, PELLET_SLOT] = np.where(seen < 0, -100, seen * PELLET_CLASSES)
    return fine


def select_sample(ep, motion, rng, split, calibrate):
    sample = rng.choice(ep.T + 1, min(ep.T + 1, 128), replace=False)
    if split == "train" and not calibrate:
        fruit = np.flatnonzero(motion[:, 6] >= 0)
        sample = np.union1d(sample, rng.choice(fruit, min(len(fruit), 80), replace=False))
    return np.sort(sample)


def collect(tape, samples, checkpoint):
    data = D.load_split(EPS)
    episodes = {sample["key"]: sample for sample in samples}
    rng = np.random.default_rng(1205)
    reader = StateReader(checkpoint)
    report = {"rejected": [], "accepted": {"train": 0, "dev": 0}}
    result = {}
    for split in ("train", "dev"):
        out = {k: [] for k in ("p", "pellet", "heading", "bonus", "player", "id", "action")}
        with np.load(ARCHIVE / f"tokens_{split}.npz") as saved:
            p, xy, offset = (saved[k] for k in ("P", "pos", "offsets"))
        for key, row in episodes.items():
            if row["split"] != split or key not in tape:
                continue
            i = row["index"]
            episode = data[split][i]
            assert episode.key == key and episode.T + 1 == offset[i + 1] - offset[i]
            motion = verify(episode, tape[key])
            if motion is None:
                report["rejected"].append(key)
                continue
            report["accepted"][split] += 1
            sample = select_sample(episode, motion, rng, split, i % 5 == 0)
            absolute = offset[i] + sample
            heading = np.where(np.isfinite(xy[absolute, 0]), motion[sample, 5] - 1, -1)
            bonus = motion[sample, 6:8].astype(np.float32)
            bonus[bonus[:, 0] < 0] = np.nan
            pellet = np.stack([pellets(D.frames_of(episode, int(t), int(t))[0]) for t in sample])
            for k, v in zip(out, (p[absolute], pellet, heading, bonus, xy[absolute], np.full(len(sample), i), motion[sample, 0])):
                out[k].append(v)
        result[split] = {k: torch.from_numpy(np.concatenate(v)) for k, v in out.items()}
        detected, _ = positions(reader.player, result[split]["p"])
        result[split]["detected"] = detected
        print(split, report["accepted"][split], len(detected), "frames", flush=True)
    return result, report


def fit(model, data, rows, steps):
    rng = np.random.default_rng(504)
    opt = torch.optim.AdamW(model.parameters(), lr=.001)
    pellet_weight = torch.tensor([1., 5., 28.])
    for i in range(steps):
        ix = rng.choice(rows, 96)
        heading = data["heading"][ix]
        usable = (heading >= 0) & data["detected"][ix, 0].isfinite()
        m, h, logit, offset = model(data["p"][ix].float(), data["detected"][ix])
        cls, local, present = target(data["bonus"][ix])
        l = F.cross_entropy(m.flatten(0, 2), data["pellet"][ix].long().flatten(), weight=pellet_weight)
        h_loss = F.cross_entropy(h, heading.clamp_min(0), reduction="none")
        loc_error = (offset[torch.arange(len(ix)), cls.clamp(max=80)] - local).square().sum(-1)
        loss = l + (h_loss * usable).sum() / usable.sum().clamp_min(1) + F.cross_entropy(logit, cls) + 8 * (loc_error * present).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if i in (0, steps // 2, steps - 1):
            print(f"fit {i + 1}/{steps}, loss {loss.item():.4f}", flush=True)


@torch.inference_mode()
def predict(model, data, ix):
    seen = []
    for chunk in ix.split(192):
        m, h, logit, offset = model(data["p"][chunk].float(), data["detected"][chunk])
        pp, cl = m.softmax(-1).max(-1)
        hp, heading = h.softmax(-1).max(-1)
        xy, bp = bonus_position(logit, offset)
        seen.append((pp, cl, hp, heading, xy, bp))
    return tuple(torch.cat(x) for x in zip(*seen))


def fscore(ok, found, valid):
    precision = (ok & found).sum().item() / max(found.sum().item(), 1)
    recall = (ok & found).sum().item() / max(valid.sum().item(), 1)
    return {"precision": precision, "recall": recall, "f1": 2 * precision * recall / max(precision + recall, 1e-9),
            "positive": int(valid.sum()), "shown": int(found.sum())}


def readings(out, data, index, thresholds, prior=None):
    pp, cl, hp, h, xy, bp = out
    pellet, heading, bonus = (data[k][index] for k in ("pellet", "heading", "bonus"))
    pd, big, hd, bd = thresholds
    drawn = torch.where(pp >= torch.where(cl == 2, big, pd), cl, 0)
    valid = pellet >= 0
    physical_sites = torch.zeros_like(valid[:1])
    physical_sites[:, PELLET_CELL, PELLET_SLOT] = True
    known_cell = valid.all(-1) & physical_sites.any(-1)
    row = {"pellets": fscore(pellet > 0, (drawn > 0) & valid, pellet > 0),
           "power_pellets": fscore(pellet == 2, (drawn == 2) & valid, pellet == 2),
           "pellet_count_mae": ((drawn > 0).sum(-1) - (pellet > 0).sum(-1)).abs()[known_cell].float().mean().item(),
           "heading": fscore((heading - 1 == h - 1) & (heading >= 0), (hp >= hd) & data["detected"][index, 0].isfinite(), heading >= 0),
           "heading_active_accuracy": (h[(heading >= 0) & (hp >= hd)] == heading[(heading >= 0) & (hp >= hd)]).float().mean().item(),
           "fruit": fscore((xy - bonus).norm(dim=-1) <= 8, (bp >= bd) & xy[:, 0].isfinite(), bonus[:, 0].isfinite())}
    if prior is not None:
        base = prior[None] > 0
        row["static_prior_pellets"] = fscore(pellet > 0, base & valid, pellet > 0)
        row["static_prior_count_mae"] = (base.sum(-1) - (pellet > 0).sum(-1)).abs()[known_cell].float().mean().item()
        no_pellet = (pellet == 0) & physical_sites
        row["empty_site_accuracy"] = float((drawn[no_pellet] == 0).float().mean())
        row["static_prior_empty_site_accuracy"] = float((~base.expand_as(pellet)[no_pellet]).float().mean())
        different = (heading >= 0) & (data["action"][index] > 0) & (heading + 1 != data["action"][index])
        m = different & (hp >= hd) & data["detected"][index, 0].isfinite()
        row["heading_disagrees_with_key"] = {"frames": int(different.sum()), "shown": int(m.sum()),
                                            "accuracy": (h[m] == heading[m]).float().mean().item()}
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--steps", type=int, default=1500)
    args = ap.parse_args()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.manual_seed(1205)
    samples = json.loads((HERE / "detail_jobs.json").read_text())
    tape = {row["key"]: row for row in map(json.loads, (HERE / "detail.jsonl").read_text().splitlines())}
    base = HERE / "display.pt"
    cache = HERE / "detail_data.pt"
    if cache.exists():
        data, report = torch.load(cache, map_location="cpu", weights_only=True)
    else:
        data, report = collect(tape, samples, base)
        torch.save((data, report), cache)
    tr, dv = data["train"], data["dev"]
    fit_rows = (tr["id"] % 5 != 0).nonzero().flatten()
    cal_rows = (tr["id"] % 5 == 0).nonzero().flatten()
    model = DetailHeads()
    fit(model, tr, fit_rows, args.steps)
    cal = predict(model.eval(), tr, cal_rows)
    thresholds = [.5] * 4
    for i, field in enumerate(("pellets", "power_pellets", "heading", "fruit")):
        def score(value):
            local = thresholds.copy()
            local[i] = value
            return readings(cal, tr, cal_rows, local)[field]["f1"]
        thresholds[i] = max((.4, .5, .6, .7, .8, .9, .95, .98), key=score)
    prior = (tr["pellet"][fit_rows] > 0).sum(0) > (tr["pellet"][fit_rows] == 0).sum(0)
    ix = torch.arange(len(dv["p"]))
    report.update(fit_frames=len(fit_rows), calibration_frames=len(cal_rows), dev_frames=len(ix), thresholds=thresholds,
                  results=readings(predict(model, dv, ix), dv, ix, thresholds, prior))
    saved = torch.load(base, map_location="cpu", weights_only=True)
    saved.update(detail=model.state_dict(), detail_thresholds=thresholds)
    tmp = HERE / "display_detail.tmp"
    torch.save(saved, tmp)
    tmp.replace(HERE / "display_detail.pt")
    (HERE / "detail_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
