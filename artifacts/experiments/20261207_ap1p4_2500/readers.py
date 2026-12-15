"""CPU-only factual reader refits for the matched Pac-Man checkpoint comparison."""
import argparse
from copy import deepcopy
import importlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from saccade import data as D, model as M, train as T
from artifacts.pacman_display.readers import PHASES, StateReader

P = importlib.import_module('artifacts.experiments.20261207_ap1p4_playability.presence')
GHOST = importlib.import_module('artifacts.experiments.20261205_remake_display.ghosts')
TRACK = importlib.import_module('artifacts.experiments.20261204_ap1p_world_test.diagnose')
HERE = Path(__file__).resolve().parent
CPU = torch.device('cpu')


class RefitReader(StateReader):
    def __init__(self, path):
        super().__init__(path)
        state = torch.load(path, map_location=CPU, weights_only=True)
        self.matrix, self.bias = state['input_matrix'], state['input_bias']

    def read(self, tokens, previous=None):
        z = torch.as_tensor(tokens).float()
        return super().read(z @ self.matrix + self.bias, previous=previous)


def sample_rows(episodes, count, seed, excluded=()):
    rng = np.random.default_rng(seed)
    possible = [i for i, ep in enumerate(episodes) if ep.T >= 180 and ep.key not in excluded]
    rows = []
    for i in rng.permutation(possible)[:count]:
        phase = D.episode_fields(episodes[i])['game_state'].numpy()
        ids = []
        for k in range(len(PHASES)):
            found = np.flatnonzero(phase == k)
            ids.extend(rng.choice(found, min(10 if k == 0 else 6, len(found)), replace=False).tolist())
        rows.extend((int(i), int(t)) for t in sorted(ids))
    return rows


def batches(seq, n):
    return (seq[start:start+n] for start in range(0, len(seq), n))


def encode(encoder, episodes, rows, labels=False):
    out, points, named, scared, phases, lives = [], [], [], [], [], []
    with torch.inference_mode():
        for group in batches(rows, 24):
            images = [D.frames_of(episodes[i], t, t)[0] for i, t in group]
            out.append(encoder.periphery(torch.from_numpy(np.stack(images)))[0].float())
            if labels:
                for (i, t), frame in zip(group, images):
                    sprites = P.PIXELS.sprites(frame)
                    none = [float('nan'), float('nan')]
                    points.append(sprites['pacman'][:2] if sprites['pacman'] is not None else none)
                    named.append([sprites[k][:2] if sprites[k] is not None else none for k in GHOST.NAMES])
                    frightened = [x[:2] for x in sprites['scared'][:4]]
                    scared.append(frightened + [none] * (4 - len(frightened)))
                    fields = D.episode_fields(episodes[i])
                    phases.append(int(fields['game_state'][t]))
                    lives.append(int(fields['lives'][t]))
    z = torch.cat(out)
    if not labels:
        return z
    return dict(p=z, player=torch.tensor(points, dtype=torch.float32), named=np.asarray(named, np.float32),
                scared=np.asarray(scared, np.float32), phase=torch.tensor(phases), lives=torch.tensor(lives))


def frozen_encoder(path):
    checkpoint = torch.load(path, map_location=CPU, weights_only=False, mmap=True)
    cfg = checkpoint['cfg']
    encoder = M.Perception(cfg).eval().requires_grad_(False)
    encoder.load_state_dict({k.removeprefix('perception.'): v for k, v in checkpoint['model'].items()
                             if k.startswith('perception.')})
    return encoder, cfg


def fit_adapter(current, reference):
    x, y = (s.flatten(0, 1).double() for s in (current, reference))
    a, b = x.mean(0), y.mean(0)
    x, y = x - a, y - b
    gram = x.T @ x
    mapping = torch.linalg.solve(gram + torch.eye(len(gram)) * (.001 * gram.diag().mean()), x.T @ y)
    return mapping.float(), (b - a @ mapping).float()


def fit_readers(reader, z, train, seed=50813):
    rng = np.random.default_rng(seed)
    heads = (reader.player, reader.ghosts, reader.heads.status)
    for h in heads:
        h.train().requires_grad_(True)
    opt = torch.optim.AdamW([v for h in heads for v in h.parameters()], lr=1.5e-4, weight_decay=1e-4)
    ghost_targets = GHOST.targets(train['named'], train['scared'])
    for _ in range(144):
        ix = torch.from_numpy(rng.integers(len(z), size=24))
        block = z[ix]
        cls, off, ok = TRACK.target(train['player'][ix])
        logits, offsets = reader.player(block)
        local = offsets[torch.arange(len(block)), cls.clamp(max=80)]
        player_loss = F.cross_entropy(logits, cls) + 10 * ((local - off).square().sum(-1) * ok).mean()
        ghost_loss = GHOST.loss(reader.ghosts, block, *(t[ix] for t in ghost_targets))
        phase, life = reader.heads.status(block.flatten(1)).split((6, 8), -1)
        status_loss = F.cross_entropy(phase, train['phase'][ix]) + .5 * F.cross_entropy(life, train['lives'][ix])
        opt.zero_grad(set_to_none=True)
        (player_loss + ghost_loss + status_loss).backward()
        opt.step()
    for h in heads:
        h.eval().requires_grad_(False)


@torch.no_grad()
def calibrate(reader, current, truth):
    xy, p = reader.player.read(current)
    y = truth['player']
    present = torch.isfinite(y[:, 0])
    dx = (xy[:, 0] - y[:, 0] + 112) % 224 - 112
    near = torch.hypot(dx, xy[:, 1] - y[:, 1]) <= 8
    scores = {}
    for th in (0., .15, .25, .35, .5, .7, .9):
        shown = torch.isfinite(xy[:, 0]) & (p >= th)
        scores[th] = ((present & ~(shown & near)) | (~present & shown)).float().mean().item()
    reader.player_threshold = min(scores, key=scores.get)
    preds = [reader.ghosts(x) for x in current.split(64)]
    preds = [torch.cat(z) for z in zip(*preds)]
    named_th, fear_th = GHOST.calibrate(preds, truth['named'], truth['scared'])
    reader.ghost_thresholds = torch.cat((named_th, torch.tensor([fear_th]))).float()


def presence_error(a, b):
    actual, shown = np.isfinite(a[..., 0]), np.isfinite(b[..., 0])
    delta = a - b
    delta[..., 0] = (delta[..., 0] + 112) % 224 - 112
    within = actual & shown & (np.linalg.norm(delta, axis=-1) <= 8)
    return dict(visible=int(actual.sum()), misses=int((actual & ~shown).sum()),
                false=int((~actual & shown).sum()), within8=int(within.sum()))


@torch.no_grad()
def qualify(reader, held):
    out = [r for x in held['p'].split(64) for r in reader.read(x)]
    points = lambda q: [float('nan'), float('nan')] if q is None else q
    p = np.array([points(r['pac']) for r in out])
    named = np.array([[points(x) for x in r['ghosts']] for r in out])
    phase = np.array([r['phase'] for r in out])
    lives = np.array([r['lives'] for r in out])
    return dict(frames=len(out), player=presence_error(held['player'].numpy(), p),
                ghosts=presence_error(held['named'], named),
                phase=float((phase == held['phase'].numpy()).mean()),
                lives=float((lives == held['lives'].numpy()).mean()))


def refit(checkpoint, name):
    out = HERE / 'run' / name
    out.mkdir(parents=True, exist_ok=True)
    digest = T.file_sha256(checkpoint)
    encoder, cfg = frozen_encoder(checkpoint)
    episodes = D.load_split(cfg)
    rows = sample_rows(episodes['train'], 88, 87122)
    owners = {a for a, t in rows}
    holdout_owners = set(sorted(owners)[::5])
    train_rows = [r for r in rows if r[0] not in holdout_owners]
    cal_rows = [r for r in rows if r[0] in holdout_owners]
    held_rows = sample_rows(episodes['dev'], 18, 87135, {4, 16, 65, 34, 29, 57, 28})
    reference, _ = frozen_encoder(P.BASE)
    base_z = encode(reference, episodes['train'], train_rows)
    del reference
    train = encode(encoder, episodes['train'], train_rows, labels=True)
    cal = encode(encoder, episodes['train'], cal_rows, labels=True)
    held = encode(encoder, episodes['dev'], held_rows, labels=True)
    matrix, bias = fit_adapter(train['p'], base_z)
    reader = StateReader(P.READER)
    original = qualify(reader, held)
    mapped = {**held, 'p': held['p'] @ matrix + bias}
    mapped_score = qualify(reader, mapped)
    fit_readers(reader, train['p'] @ matrix + bias, train)
    calibrate(reader, cal['p'] @ matrix + bias, cal)
    same = qualify(reader, mapped)
    original_bundle = torch.load(P.READER, map_location=CPU, weights_only=True)
    out_state = deepcopy(original_bundle)
    for k in ('player', 'heads', 'ghosts'):
        out_state[k] = getattr(reader, k).state_dict()
    out_state.update(world_sha256=digest, input_matrix=matrix, input_bias=bias,
                     player_threshold=reader.player_threshold, ghost_thresholds=reader.ghost_thresholds)
    torch.save(out_state, out / 'reader.pt')
    metrics = dict(checkpoint=str(checkpoint), sha256=digest, training_frames=len(train_rows), calibration_frames=len(cal_rows),
                   heldout_frames=len(held_rows), old_bundle=original, calibrated_input=mapped_score, refitted=same)
    (out / 'factual.json').write_text(json.dumps(metrics, indent=2) + '\n')
    print(name, json.dumps(metrics), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('label')
    a = parser.parse_args()
    torch.set_num_threads(2)
    refit(a.checkpoint, a.label)


if __name__ == '__main__':
    main()
