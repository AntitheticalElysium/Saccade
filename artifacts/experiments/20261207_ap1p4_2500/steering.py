"""Compare the same 32 DEV decision roots with qualified checkpoint-specific refits."""
import importlib
import json
from types import SimpleNamespace

import numpy as np
import torch

from saccade import data as D
from .replay import CPS, RUN, CPU, V4
from .readers import RefitReader

P4 = importlib.import_module('artifacts.experiments.20261206_ap1_pacman_v4.panel_v4')


class Tracker:
    def __init__(self, reader):
        self.reader = reader

    def read(self, tokens):
        r = self.reader
        xy, p = r.player.read(tokens.float() @ r.matrix + r.bias)
        return xy.masked_fill((p < r.player_threshold)[..., None], float('nan')), p


def main():
    torch.set_num_threads(2)
    api = P4.PANEL
    panel = json.loads((api.HERE / 'run/sealed_v4_dev.json').read_text())
    panel['trials'] = panel['trials'][:32]
    n = len(panel['trials'])
    api.SHORT.warm_short = P4.warm_short
    passed, result = {}, {}
    for name in ('step500', 'step2000', 'step2500'):
        model, cfg = V4.load(CPS[name], CPU)
        eps = D.load_split(cfg)['dev']
        refit = RefitReader(RUN / name / 'reader.pt')
        reader = SimpleNamespace(player=Tracker(refit))
        draws, tracks = api.evaluate(panel, model, cfg, eps, reader)
        both = P4.both(panel, tracks)
        passed[name] = both.astype(float)
        floor = api.factual_floor(panel, model, eps, reader)['both_first_directions_correct']
        result[name] = dict(both=both.sum(1).tolist(), factual_floor=floor, draws=draws)
        print(name, result[name]['both'], 'factual floor', floor, flush=True)
        del model
    samples = np.random.default_rng(3007).integers(n, size=(12000, n))
    for ref in ('step500', 'step2000'):
        diff = (passed['step2500'] - passed[ref]).mean(0)
        result['minus_' + ref] = [float(diff.mean()), *np.quantile(diff[samples].mean(1), [.025, .975]).tolist()]
    (RUN / 'steering.json').write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
