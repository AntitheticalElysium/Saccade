"""Controlled readout of native one-step dreams for which the real continuation is still comparable."""
import argparse
import importlib
import json

import numpy as np
import torch

from saccade import data as D, model as M

from .reader_audit import P, G, predicts, score, windows
from .temporal import Adapter, HISTORY, REFIT, RUN, mapped

PANEL = importlib.import_module("artifacts.experiments.20261206_ap1_pacman_v4.panel_v4")
SOURCE = importlib.import_module("artifacts.experiments.20261207_ap1p4_2500.replay")


def roots(episodes, excluded, per_kind):
    rng = np.random.default_rng(20981)
    pool = {"active": [], "death": [], "ready": [], "resume": [], "standby": []}
    for i in rng.permutation(len(episodes)):
        ep = episodes[i]
        if ep.key in excluded:
            continue
        state = D.episode_fields(ep)["game_state"].numpy()
        prev = np.r_[state[:1], state[:-1]]
        masks = {"active": (prev == 0) & (state == 0), "death": (prev == 0) & (state == 2),
                 "ready": (prev == 2) & (state == 1), "resume": (prev == 1) & (state == 0),
                 "standby": (prev == 1) & (state == 1)}
        for k, mask in masks.items():
            sites = np.flatnonzero(mask)
            legal = sites[sites >= 64]
            if len(legal) and len(pool[k]) < per_kind:
                pool[k].append((int(i), int(rng.choice(legal))))
        if all(len(rows) >= per_kind for rows in pool.values()):
            break
    return pool


@torch.inference_mode()
def collect(label, per_kind, split_name):
    checkpoint = SOURCE.CPS[label]
    model, cfg = SOURCE.V4.load(checkpoint, REFIT.CPU)
    split = D.load_split(cfg)[split_name]
    overlap = set()
    if split_name == "dev":
        overlap = {split[i].key for i, a, b in windows(split, 22, 25847, {r["episode"] for r in SOURCE.starts()})}
        overlap.update(r["episode"] for r in SOURCE.starts())
    out = {}
    for cohort, cases in roots(split, overlap, per_kind).items():
        entries = []
        for i, t in cases:
            ep = split[i]
            fields = D.episode_fields(ep)
            rgb = D.frames_of(ep, t+1-HISTORY, t)
            real = model.perception.periphery(torch.from_numpy(rgb))[0].float()
            cache, _, b, _, record, shapes = PANEL.warm_short(model, cfg, split, i, t, 48)
            action = fields["actions_taken"][t-1].reshape(1, 1).long()
            fix = torch.full((1, 1, 2), 4, dtype=torch.long)
            gen = torch.Generator().manual_seed(6339 + t + i * 271)
            parts = M.sample(model.denoiser, shapes, action, (model.belief.memory(b), record[:, None]),
                             fix, cache, cfg, gen)
            predicted = real.clone()
            predicted[-1] = parts[0][0, 0].float()
            s = P.PIXELS.sprites(rgb[-1])
            absent = (float("nan"), float("nan"))
            points = [[s[k][:2] if s[k] is not None else absent for k in ("pacman", *G.NAMES)]]
            frightened = [v[:2] for v in s["scared"][:4]]
            entries.append(dict(real=real, dream=predicted, points=torch.tensor(points),
                                scared=torch.tensor([frightened + [absent] * (4 - len(frightened))]),
                                phase=fields["game_state"][t:t+1], lives=fields["lives"][t:t+1],
                                episode=ep.key, t=t))
        out[cohort] = entries
        print(cohort, len(entries), flush=True)
    suffix = "-train" if split_name == "train" else ""
    torch.save(out, RUN / f"{label}-one-step{suffix}.pt")


@torch.inference_mode()
def audit(label):
    reader = REFIT.RefitReader(REFIT.HERE / "run" / label / "reader.pt")
    adapters = {}
    for name in ("frame", "causal"):
        state = torch.load(RUN / f"{label}-{name}.pt", map_location="cpu", weights_only=True)
        assert state["world_sha256"] == reader.world_sha256
        adapters[name] = Adapter().eval().requires_grad_(False)
        adapters[name].load_state_dict(state["adapter"])
    saved = torch.load(RUN / f"{label}-one-step.pt", map_location="cpu", weights_only=True)
    report = {}
    for test in ("real", "dream"):
        results = {}
        for cohort, entries in saved.items():
            if not entries:
                continue
            result = results[cohort] = {}
            h = mapped(reader, torch.stack([row[test] for row in entries]))
            for name in ("raw", "frame", "causal", "causal_no_past"):
                expected = predicts(reader, adapters.get("causal" if name == "causal_no_past" else name), name, h)
                stats = {}
                for p, r in zip(expected, entries):
                    score({**r, "points": r["points"].numpy(), "scared": r["scared"].numpy()}, [p], stats)
                result[name] = stats
        report[test] = results
    (RUN / f"{label}-one-step.json").write_text(json.dumps(report, indent=2) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--label", choices=SOURCE.CPS, default="step2500")
    ap.add_argument("--per-cohort", type=int, default=12)
    ap.add_argument("--split", choices=("train", "dev"), default="dev")
    ap.add_argument("--score-only", action="store_true")
    ap.add_argument("--collect-only", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(2)
    if not args.score_only:
        collect(args.label, args.per_cohort, args.split)
    if not args.collect_only:
        audit(args.label)


if __name__ == "__main__":
    main()
