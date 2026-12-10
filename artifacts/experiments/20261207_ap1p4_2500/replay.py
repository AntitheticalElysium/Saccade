"""Capture matched native dreams and score them with checkpoint-specific readers."""
import argparse
import importlib
import json
from pathlib import Path

import numpy as np
import torch

from saccade import data as D, train as T
from .readers import HERE, CPU, P, RefitReader

DEMO, V4 = P.DEMO, P.V4
RUN = HERE / 'run'
STEM = HERE.parent / '20261207_ap1p4_finetune/run'
CPS = {'step500': STEM / 'world/ckpt_52.pt', 'step2000': STEM / 'regraded/ckpt_29.pt',
       'step2500': STEM / 'regraded/ckpt_30.pt'}
PHASES = importlib.import_module('artifacts.pacman_display.state').PHASES


def starts():
    return json.loads((P.HERE / 'step500.json').read_text())['rows']


@torch.inference_mode()
def capture(label, mode):
    source = CPS[label]
    model, cfg = V4.load(source, CPU)
    heads = None
    if mode == 'eye20':
        # This is the served head that actually acquired the training frames between 2,000 and 2,500.
        heads = torch.load(CPS['step2000'], map_location=CPU, weights_only=False, mmap=True)['fixation_controller']
        if heads['rung'] != 1 or heads['served_version'] == 0:
            raise ValueError('Expected the published 20% training eye')
        eye = DEMO.Eye(model, heads['published'], heads['settings']['temperature'], 1.)
    episodes = D.load_split(cfg)['dev']
    ids = {e.key: i for i, e in enumerate(episodes)}
    out = RUN / label
    out.mkdir(parents=True, exist_ok=True)
    recorded = []
    for j, spec in enumerate(starts()):
        i = ids[spec['episode']]
        ep = episodes[i]
        begin, seed, n = spec['prefix'], spec['seed'], spec['factual']['frames']
        fields = D.episode_fields(ep)
        actions = fields['actions_taken'][begin-1:begin-1+n].numpy()
        session = DEMO.Session(model, cfg, episodes, i, begin, seed)
        coin = np.random.default_rng(seed + 42291).random(n) < .2
        if heads is not None:
            session.mean, session.std = heads['mean'], heads['std']
        z, rewards, looks = [], [], []
        for k, a in enumerate(actions):
            session.eye = eye if heads is not None and coin[k] else None
            obs = session.step(int(a))
            z.append(obs.periphery)
            rewards.append(obs.reward)
            looks.append(session.last_fix)
            if obs.terminal:
                break
        np.savez(out / f'{mode}-{j}.npz', initial=session.initial_tokens.numpy(), periphery=torch.stack(z).numpy(),
                 rewards=np.asarray(rewards), looks=np.asarray(looks), keys=actions)
        row = dict(episode=ep.key, index=i, prefix=begin, seed=seed, expected=n, frames=len(z),
                   ended=session.terminal, initial_score=session.score, level=int(fields['level'][begin-1]))
        recorded.append(row)
        print(label, mode, row, flush=True)
    report = dict(checkpoint_sha256=T.file_sha256(source), mode=mode,
                  served_version=None if heads is None else heads['served_version'], rows=recorded)
    (out / (mode + '.json')).write_text(json.dumps(report, indent=2) + '\n')


@torch.inference_mode()
def score(label, mode):
    directory = RUN / label
    report = json.loads((directory / (mode + '.json')).read_text())
    reader = RefitReader(directory / 'reader.pt')
    if reader.world_sha256 != report['checkpoint_sha256']:
        raise ValueError('The replay and the refitted reader belong to different checkpoints')
    _, cfg = frozen_cfg(CPS[label])
    eps = D.load_split(cfg)['dev']
    out = []
    for j, info in enumerate(report['rows']):
        ep = eps[info['index']]
        assert ep.key == info['episode']
        begin, n = info['prefix'], info['frames']
        with np.load(directory / f'{mode}-{j}.npz') as saved:
            decoded = P.decode(reader, torch.from_numpy(saved['periphery']))
        frame = D.frames_of(ep, begin, begin+n-1)
        truth = list(map(P.pixels, frame))
        state = D.episode_fields(ep)['game_state'][begin:begin+n].numpy()
        out.append(dict(**info, scores=P.stats(truth, decoded, state == 0),
                        decoded_phase_count=np.bincount([x[-1] for x in decoded], minlength=len(PHASES)).tolist(),
                        factual_phase_count=np.bincount(state, minlength=len(PHASES)).tolist()))
    (directory / (mode + '-scores.json')).write_text(json.dumps(out, indent=2) + '\n')
    print(label, mode, [{k: row['scores'][k] for k in ('misses', 'within_8px', 'visible')} for row in out], flush=True)


def frozen_cfg(path):
    checkpoint = torch.load(path, map_location=CPU, weights_only=False, mmap=True)
    return checkpoint['state']['update'], checkpoint['cfg']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('label', choices=CPS)
    parser.add_argument('mode', choices=('uniform', 'eye20'))
    parser.add_argument('--score-only', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(2)
    if not args.score_only:
        capture(args.label, args.mode)
    if (RUN / args.label / 'reader.pt').exists():
        score(args.label, args.mode)


if __name__ == '__main__':
    main()
