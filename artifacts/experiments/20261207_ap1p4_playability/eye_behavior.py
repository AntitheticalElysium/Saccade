"""Frozen native dream screen, uniform versus 20% candidate with paired mixture draws."""
import argparse
import importlib
import json
from pathlib import Path

import numpy as np
import torch

from .presence import D, DEMO, DEV, EXPS, HERE, READER, StateReader, V4, decode, pixels, stats

SOURCE = EXPS / '20261207_ap1p4_finetune/run/full/ckpt_28.pt'
FORK = importlib.import_module('artifacts.experiments.20261206_pacman_eye_cpu.dream_gate').fork
HORIZON, START = 24, 112


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=SOURCE)
    parser.add_argument('--label', default='eye_behavior1500')
    parser.add_argument('--published', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(2)
    result = []
    model, cfg = V4.load(args.checkpoint, DEV)
    ck = torch.load(args.checkpoint, map_location='cpu', weights_only=False, mmap=True)['fixation_controller']
    if args.published and ck['rung'] != 1:
        raise ValueError('The paired 20% test needs a checkpoint at the first published rung')
    eye = DEMO.Eye(model, ck['published' if args.published else 'candidate'], ck['settings']['temperature'], 1.)
    episodes = D.load_split(cfg)['dev']
    reader = StateReader(READER)
    for idx in np.random.default_rng(261208).permutation(len(episodes)):
        i = int(idx)
        episode = episodes[i]
        fields = D.episode_fields(episode)
        active = fields['game_state'][START:START + HORIZON].numpy() == 0
        if len(active) != HORIZON or not active.all():
            continue
        rgb = D.frames_of(episode, START, START + HORIZON - 1)
        truth = list(map(pixels, rgb))
        if sum(sum(x is not None for x in row[1:]) for row in truth) < HORIZON:
            continue
        start = DEMO.Session(model, cfg, episodes, i, START, 50111 + i)
        coins = np.random.default_rng(97187 + i).random(HORIZON) < .2
        actions = fields['actions_taken'][START - 1:START - 1 + HORIZON]
        record = {}
        for mode in ('uniform', 'eye20'):
            session = FORK(start)
            session.eye_gen = torch.Generator().manual_seed(60617 + i)
            session.mean, session.std = ck['mean'], ck['std']
            z, looks = [], []
            for j, action in enumerate(actions):
                session.eye = eye if mode == 'eye20' and coins[j] else None
                obs = session.step(int(action))
                z.append(obs.periphery)
                looks.append(session.last_fix)
                if obs.terminal:
                    break
            got = decode(reader, torch.stack(z))
            record[mode] = dict(ended=len(z) < HORIZON, looks=looks)
            record[mode]['decoded'] = got
        # Align observed horizons if either model drew a terminal outcome.
        n = min(len(r['decoded']) for r in record.values())
        for arm in record.values():
            arm['stats'] = stats(truth[:n], arm.pop('decoded')[:n], active[:n])
        result.append(dict(episode=episode.key, seed=50111+i, played=n, coin_count=int(coins[:n].sum()), **record))
        print(episode.key, {m:r['stats'] for m,r in record.items()}, flush=True)
        if len(result) == 8:
            break
    report = dict(checkpoint=str(args.checkpoint), head_version=ck['served_version'] if args.published else ck['version'],
                  horizon=HORIZON, rows=result)
    (HERE / (args.label + '.json')).write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    main()
