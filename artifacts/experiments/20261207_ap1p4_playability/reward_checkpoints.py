"""Replay the fixed v4 reward-event panel at the fine-tune checkpoints, for the native reward head."""
import importlib
import json

import torch

from .presence import D, DEV, EXPS, HERE, V4

R = importlib.import_module('artifacts.experiments.20261207_pacman_v4_review.reward_events')


def main():
    torch.set_num_threads(2)
    episodes = D.load_split({'data': {'corpus': 'artifacts/pacman_support_v4', 'monitor_fraction': 0}})['dev']
    panels = R.panel(episodes)
    choices = ('pellet', 'no_score', 'energizer_eaten', 'fruit_eaten')
    run = EXPS / '20261207_ap1p4_finetune/run'
    base = json.loads((R.HERE / 'reward_events.json').read_text())['v4']
    data = {'v4': {name: base['events'][name] for name in choices}}
    for name, checkpoint in (('step500', 'world/ckpt_52.pt'), ('step1000', 'full/ckpt_27.pt'),
                             ('step1500', 'full/ckpt_28.pt')):
        model, cfg = V4.load(run / checkpoint, DEV)
        data[name] = {}
        for role in choices:
            r = R.evaluate(model, cfg, R.V4.warm_short, episodes, panels[role])
            data[name][role] = r
            print(name, role, sum(q['generated_argmax'] for q in r), '/', len(r), flush=True)
        del model
        (HERE / 'reward_checkpoints.json').write_text(json.dumps(data, indent=2) + '\n')


if __name__ == '__main__':
    main()
