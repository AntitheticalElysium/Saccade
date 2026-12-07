"""A fresh phase-only diagnostic at step 500. Train on factual TRAIN pixels and judge on the held replay."""
import argparse
import importlib
import json
from pathlib import Path

import numpy as np
import torch

from .presence import D, DEV, EXPS, HERE, V4

OLD = importlib.import_module("artifacts.experiments.20261207_pacman_v4_review.events")
CHECKPOINT = EXPS / "20261207_ap1p4_finetune/run/world/ckpt_52.pt"


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=CHECKPOINT)
    parser.add_argument('--label', default='phase_probe')
    args = parser.parse_args()
    torch.set_num_threads(2)
    world, cfg = V4.load(args.checkpoint, DEV)
    split = D.load_split(cfg)
    train = split["train"]
    rng = np.random.default_rng(120754)
    complete = np.flatnonzero([e.T >= 180 for e in train])
    samples, labels = [], []
    for i in rng.choice(complete, 128, replace=False):
        phases = D.episode_fields(train[i])["game_state"].numpy()
        for kind in range(6):
            indices = np.flatnonzero(phases == kind)
            choices = rng.choice(indices, min(len(indices), 8), replace=False)
            samples.extend((int(i), int(t)) for t in choices)
            labels.extend([kind] * len(choices))
    z, _ = OLD.encode(world, train, samples)
    labels = np.asarray(labels)
    read = OLD.ridge(z.reshape(len(z), -1), np.eye(6, dtype=np.float32)[labels])

    dev = split["dev"]
    r = json.loads((HERE / "step500.json").read_text())["rows"]
    indices = {e.key: i for i, e in enumerate(dev)}
    results = []
    for row in r:
        i, start, n = indices[row["episode"]], row["prefix"], row["sampled"]["frames"]
        fields = D.episode_fields(dev[i])
        truth = fields["game_state"][start:start+n].numpy()
        frames = torch.from_numpy(D.frames_of(dev[i], start, start+n-1))
        factual = world.perception.periphery(frames)[0].numpy()
        earlier = read(factual.reshape(n, -1)).argmax(-1)
        result = dict(game=dev[i].key, factual_right=int((earlier == truth).sum()), frames=n,
                      factual_active_right=int(((truth == 0) & (earlier == 0)).sum()),
                      factual_active=int((truth == 0).sum()))
        if not results:
            session = V4.Session(world, cfg, dev, i, start, row["seed"])
            dream = []
            for key in fields["actions_taken"][start-1:start-1+n]:
                obs = session.step(int(key))
                dream.append(obs.periphery)
                if obs.terminal:
                    break
            forecast = torch.stack(dream).flatten(1).numpy()
            phase = read(forecast).argmax(-1)
            result["dream_active"] = int((phase == 0).sum())
            result["dream_active_when_factual_active"] = int(((truth[:len(phase)] == 0) & (phase == 0)).sum())
            result["phase_counts"] = np.bincount(phase, minlength=6).tolist()
        results.append(result)
        print(result, flush=True)
    report = dict(training_examples=len(labels), train_phase_counts=np.bincount(labels, minlength=6).tolist(), rows=results)
    (HERE / (args.label + '.json')).write_text(json.dumps(report, indent=2) + '\n')


if __name__ == "__main__":
    main()
