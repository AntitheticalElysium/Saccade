"""CPU first-32 DEV transfer screen using the original v4 tracker and paired sampler draws."""
import importlib
import json

import numpy as np
import torch

from saccade import data as D
from artifacts.pacman_display.readers import StateReader

from .presence import DEV, EXPS, HERE, READER, V4

P4 = importlib.import_module('artifacts.experiments.20261206_ap1_pacman_v4.panel_v4')


def main():
    torch.set_num_threads(2)
    panel_api = P4.PANEL
    panel = json.loads((panel_api.HERE / 'run/sealed_v4_dev.json').read_text())
    panel['trials'] = panel['trials'][:32]
    n = len(panel['trials'])
    panel_api.SHORT.warm_short = P4.warm_short
    reader = StateReader(READER)
    v4 = {k: v[:, :n] for k, v in np.load(P4.HERE / 'run/judge/v4_dev_tracks.npz').items()}
    passed = {'v4': P4.both(panel, v4)}
    out = {'v4': dict(counts=passed['v4'].sum(1).tolist())}
    for name, rel in (('step500', 'world/ckpt_52.pt'), ('step1000', 'full/ckpt_27.pt')):
        source = EXPS / '20261207_ap1p4_finetune/run' / rel
        model, cfg = V4.load(source, DEV)
        episodes = D.load_split(cfg)['dev']
        report, tracks = panel_api.evaluate(panel, model, cfg, episodes, reader)
        passed[name] = P4.both(panel, tracks)
        floor = panel_api.factual_floor(panel, model, episodes, reader)
        out[name] = dict(counts=passed[name].sum(1).tolist(), factual_floor=floor, draws=report)
        print(name, out[name]['counts'], floor['both_first_directions_correct'], flush=True)
        del model
    samples = np.random.default_rng(3007).integers(n, size=(12000, n))
    for name, ref in (('step500', 'v4'), ('step1000', 'step500'), ('step1000', 'v4')):
        diff = (passed[name].astype(float) - passed[ref]).mean(0)
        out[name + '_minus_' + ref] = [float(diff.mean()), *np.quantile(diff[samples].mean(1), [.025, .975]).tolist()]
    (HERE / 'steering_screen.json').write_text(json.dumps(out, indent=2) + '\n')


if __name__ == '__main__':
    main()
