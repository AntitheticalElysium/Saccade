"""Paired DEV steering comparison after a factual TRAIN-only token alignment."""
import argparse
import json
from types import SimpleNamespace

import numpy as np
import torch

from .presence import BASE, D, DEV, EXPS, HERE, READER, StateReader, V4
from .steering_screen import P4


def training_views(episodes):
    rng = np.random.default_rng(90523)
    (choices,) = np.nonzero(np.array([e.T >= 180 for e in episodes]))
    images = []
    for i in rng.choice(choices, 48, replace=False):
        episode = episodes[i]
        phases = D.episode_fields(episode)['game_state'].numpy()
        active = np.flatnonzero(phases == 0)
        for t in rng.choice(active, min(8, len(active)), replace=False):
            images.append(D.frames_of(episode, int(t), int(t))[0])
    return torch.from_numpy(np.stack(images))


def encode(world, images):
    return torch.cat([world.perception.periphery(part)[0].float() for part in images.split(32)])


class AlignedTracker:
    def __init__(self, reader, current, base):
        self.reader = reader
        x, y = (q.flatten(0, 1).double() for q in (current, base))
        self.in_mean, self.out_mean = x.mean(0), y.mean(0)
        x, y = x - self.in_mean, y - self.out_mean
        gram = x.T @ x
        self.weights = torch.linalg.solve(gram + torch.eye(len(gram)) * (0.001 * gram.diag().mean()), x.T @ y)

    def read(self, tokens):
        aligned = ((tokens.double() - self.in_mean) @ self.weights + self.out_mean).float()
        return self.reader.read(aligned)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--latest', action='store_true', help='Compare 1,500 and 2,000 directly on the same panel')
    args = parser.parse_args()
    torch.set_num_threads(2)
    source = EXPS / '20261207_ap1p4_finetune/run'
    api = P4.PANEL
    panel = json.loads((api.HERE / 'run/sealed_v4_dev.json').read_text())
    panel['trials'] = panel['trials'][:32]
    n = len(panel['trials'])
    api.SHORT.warm_short = P4.warm_short
    reader = StateReader(READER)
    original, cfg = V4.load(BASE, DEV)
    ds = D.load_split(cfg)
    images = training_views(ds['train'])
    base = encode(original, images)
    facts = api.factual_floor(panel, original, ds['dev'], reader)['both_first_directions_correct']
    del original
    traces = {k: v[:, :n] for k, v in np.load(P4.HERE / 'run/judge/v4_dev_tracks.npz').items()}
    passed = {'v4': P4.both(panel, traces)}
    out = {'v4': dict(counts=passed['v4'].sum(1).tolist(), factual_floor=facts), 'training_views': len(images)}
    arms = (('step1500', 'full/ckpt_28.pt'), ('step2000', 'regraded/ckpt_29.pt')) if args.latest else (
        ('step500', 'world/ckpt_52.pt'), ('step1000', 'full/ckpt_27.pt'), ('step1500', 'full/ckpt_28.pt'))
    for name, rel in arms:
        model, _ = V4.load(source / rel, DEV)
        aligned = SimpleNamespace(player=AlignedTracker(reader.player, encode(model, images), base))
        report, tracks = api.evaluate(panel, model, cfg, ds['dev'], aligned)
        passed[name] = P4.both(panel, tracks)
        observed = api.factual_floor(panel, model, ds['dev'], aligned)['both_first_directions_correct']
        raw = api.factual_floor(panel, model, ds['dev'], reader)['both_first_directions_correct']
        out[name] = dict(counts=passed[name].sum(1).tolist(), factual_floor=observed, raw_floor=raw, draws=report)
        print(name, out[name]['counts'], 'factual floor', observed, 'unaligned floor', raw, flush=True)
        del model
    samples = np.random.default_rng(3007).integers(n, size=(12000, n))
    comparisons = (('step2000', 'step1500'), ('step2000', 'v4')) if args.latest else (
        ('step500', 'v4'), ('step1000', 'step500'), ('step1500', 'step500'), ('step1500', 'step1000'))
    for name, ref in comparisons:
        diff = (passed[name].astype(float) - passed[ref]).mean(0)
        out[name + '_minus_' + ref] = [float(diff.mean()), *np.quantile(diff[samples].mean(1), [.025, .975]).tolist()]
    filename = 'steering_calibrated_2000.json' if args.latest else 'steering_calibrated.json'
    (HERE / filename).write_text(json.dumps(out, indent=2) + '\n')


if __name__ == '__main__':
    main()
