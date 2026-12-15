"""CPU-only, bounded source qualification. See PLAN.md before interpreting outputs."""
import os

os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['JAX_PLATFORMS'] = 'cpu'
for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[name] = '2'

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from saccade import data as D, model as M
from saccade.eval import s1 as S

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
LABELS = ROOT / 'artifacts/eda/s0/s0_dev_labels.npz'
KINDS = (('cows', 2), ('zombies', 1), ('skeletons', 3))
MOVES = np.array([[0, 0], [0, -1], [0, 1], [-1, 0], [1, 0]])
CHECKPOINTS = {
    'f2': ROOT / 'artifacts/experiments/20261103_p1f2/run/ckpt_10.pt',
    'f3': ROOT / 'artifacts/experiments/20261105_p1f3/run/ckpt_10.pt',
}
R = 32


def write(name, obj):
    p = HERE / name
    tmp = p.with_suffix(p.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')
    tmp.replace(p)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def sources():
    with np.load(LABELS) as stream:
        L = {k: stream[k] for k in stream.files}
    so = np.r_[0, np.cumsum(L['ep_T'] + 1)]
    ao = np.r_[0, np.cumsum(L['ep_T'])]
    rows = []
    for e, length in enumerate(L['ep_T'][:400]):
        start, end = so[e:e + 2]
        actions = L['t_action'][ao[e]:ao[e + 1]]
        for kind, ky in KINDS:
            mask = L[f's_{kind}_m'][start:end].astype(bool)
            pos = L[f's_{kind}_p'][start:end]
            rel = pos - L['s_pos'][start:end, None]
            visible = mask & (abs(rel[..., 0]) <= 3) & (abs(rel[..., 1]) <= 4)
            cs = np.concatenate([np.zeros((1, mask.shape[1]), int), np.cumsum(visible, axis=0)])
            prev8 = np.zeros_like(mask)
            prev8[8:] = cs[8:-1] - cs[:-9] > 0
            common = (~L['s_sleep'][start:end - 1].astype(bool)
                      & (L['s_body'][start:end - 1, 0] > 2)
                      & (L['s_light'][start:end - 1] < .5)
                      & (actions >= 0) & (actions <= 4)
                      & (np.arange(length) >= 8))
            sep = abs(pos[:-1, :, None] - pos[:-1, None, :]).sum(-1)
            near = ((sep <= 3) & mask[:-1, None, :]
                    & ~np.eye(mask.shape[1], dtype=bool)[None]).any(-1)
            eligible = (visible[:-1] & ~prev8[:-1] & common[:, None]
                        & (abs(rel[:-1]).sum(-1) >= 3) & ~near)
            for t, j in zip(*np.where(eligible)):
                row, col = (rel[t, j] + np.array([3, 4])).tolist()
                dr, dc = MOVES[actions[t]]
                interior = (1 <= row <= 5 and 1 <= col <= 7
                            and 1 <= row - dr <= 5 and 1 <= col - dc <= 7)
                older = np.flatnonzero(visible[:t, j])
                rows.append(dict(e=e, t=int(t), j=int(j), kind=kind, ky=ky,
                                 cell=int(row * 9 + col), world=pos[t, j].tolist(),
                                 light=float(L['s_light'][start + t]), action=int(actions[t]),
                                 shard=int(L['ep_shard'][e]), slot=int(L['ep_slot'][e]),
                                 original_interior=bool(interior),
                                 last_geometric_sighting_gap=int(t - older[-1]) if len(older) else None))
    return sorted(rows, key=lambda r: (r['e'], r['t'], r['cell'], r['kind']))


def load_models():
    models, pins = {}, {}
    for name, checkpoint in CHECKPOINTS.items():
        saved = torch.load(checkpoint, map_location='cpu', weights_only=False, mmap=True)
        cfg = saved['cfg']
        modules = {'perception': M.Perception(cfg), 'tsp': M.TSP(cfg), 'pixels': M.PixelDecoder(cfg)}
        for key, module in modules.items():
            module.load_state_dict({k[len(key) + 1:]: v for k, v in saved['model'].items()
                                    if k.startswith(key + '.')})
            module.eval().requires_grad_(False)
        reader_path = checkpoint.parent / 's1/results.reader.pt'
        modules['reader'] = S.load_reader(reader_path, checkpoint, 'cpu')
        models[name] = modules
        pins[name] = {'checkpoint': str(checkpoint.relative_to(ROOT)), 'sha256': sha(checkpoint),
                      'reader': str(reader_path.relative_to(ROOT)), 'reader_sha256': sha(reader_path)}
        del saved
    assert not torch.cuda.is_initialized()
    return models, pins


@torch.inference_mode()
def screen(rows, models):
    # Groups retain corpus order. mmap'ed shards are released after each group.
    for begin in range(0, len(rows), 32):
        block = rows[begin:begin + 32]
        frames = torch.stack([D.RP.episode_fields(r['shard'], r['slot'])['observations'][r['t']]
                              for r in block])
        fixes = torch.tensor([[min(7, max(1, r['cell'] // 9)), min(7, max(1, r['cell'] % 9))]
                              for r in block])
        cells = torch.tensor([r['cell'] for r in block])
        for name, modules in models.items():
            P = modules['perception'](frames, fixes)
            prob = modules['reader'](torch.cat([P.p[torch.arange(len(block)), cells], P.v], -1))['kind'].softmax(-1)
            for r, value in zip(block, prob.tolist()):
                r[name] = {'kind_probabilities': value, 'missed': int(np.argmax(value)) != r['ky']}
        D.RP._shard.cache_clear()
        if begin % 256 == 0:
            print('screen', begin, '/', len(rows), flush=True)
    chosen, used = [], {}
    for r in rows:
        missed = r['f3']['missed']
        used_kind = used.setdefault(r['kind'], set())
        count = sum(a['kind'] == r['kind'] and a['f3']['missed'] == missed for a in chosen)
        if count < (8 if missed else 4) and r['e'] not in used_kind:
            chosen.append(r)
            used_kind.add(r['e'])
    return chosen


def remove(state, r):
    import jax.numpy as jnp
    world = np.asarray(r['world'])
    mob = getattr(state, r['kind'])
    assert bool(mob.mask[r['j']]) and np.array_equal(np.asarray(mob.position[r['j']]), world)
    absent = state.replace(**{r['kind']: mob.replace(mask=mob.mask.at[r['j']].set(False),
                                                   health=mob.health.at[r['j']].set(0))})
    occupied = any(bool((np.asarray(getattr(absent, kind).mask)
                         & (np.asarray(getattr(absent, kind).position) == world).all(-1)).any())
                   for kind, _ in KINDS)
    return absent.replace(mob_map=absent.mob_map.at[world[0], world[1]].set(jnp.asarray(occupied)))


@torch.inference_mode()
def observation_readings(modules, frames, r):
    # Pair-major [present, removed], one render-key axis, one whole frame.
    x = torch.from_numpy(np.asarray(frames).copy()).reshape(-1, 63, 63, 3)
    fixation = torch.tensor([min(7, max(1, r['cell'] // 9)), min(7, max(1, r['cell'] % 9))])
    fix = fixation.expand(len(x), -1)
    cells = M.window(fix)
    slot = int((cells[0] == r['cell']).nonzero()[0, 0])
    P = modules['perception'](x, fix)
    coarse = modules['reader'](torch.cat([P.p[:, r['cell']], P.v], -1))['kind'].argmax(-1).reshape(2, R)
    mean, _ = modules['pixels'](modules['tsp'].reconstruct(P.g, P.v, cells), P.v, cells)
    decoded = ((mean[:, slot] + 1) * 127.5).reshape(2, R, -1)
    targets = M.cell_pixels(M.crop(x, fix))[:, slot].float().reshape(2, R, -1)
    contrast = targets[0] - targets[1]
    differs = contrast != 0
    assert bool(differs.any(-1).all()), 'rendered alternatives identical at selected source cell'
    errors = ((decoded[:, None] - targets[None]).square() * differs[None, None]).sum(-1) / differs.sum(-1)[None, None]
    choices = errors.argmin(1)
    recovered = ((decoded[0] - decoded[1]) * contrast).sum(-1) / contrast.square().sum(-1)
    return dict(coarse_present_recall=float((coarse[0] == r['ky']).float().mean()),
                coarse_absent_specificity=float((coarse[1] != r['ky']).float().mean()),
                fine_present_choice=float((choices[0] == 0).float().mean()),
                fine_absent_choice=float((choices[1] == 1).float().mean()),
                mean_recovered_pixel_contrast=float(recovered.mean()),
                coarse_readings=coarse.tolist(), fine_template_choices=choices.tolist())


@torch.inference_mode()
def successor_readings(modules, frames, masks, truth, r):
    x = torch.from_numpy(np.asarray(frames).copy()).reshape(-1, 63, 63, 3)
    P = modules['perception'](x, torch.tensor([7, 1]).expand(len(x), -1))
    v = P.v[:, None].expand(-1, 63, -1)
    pred = modules['reader'](torch.cat([P.p[:, :63], v], -1))['kind'].argmax(-1).reshape(2, R, 63).numpy()
    event = ((pred == r['ky']) & masks).any(-1)
    positives = truth.astype(bool)
    tp, neg = int(positives.sum()), int((~positives).sum())
    return dict(reader_event_probability=event.mean(-1).tolist(),
                sensitivity=float(event[positives].mean()) if tp else None,
                specificity=float((~event[~positives]).mean()) if neg else None,
                positive_worlds=tp, negative_worlds=neg, readings=event.tolist())


def qualify(chosen, models):
    import jax
    import jax.numpy as jnp
    assert jax.default_backend() == 'cpu'
    _, _, _, step, render = D.RP.env_and_render()
    render_keys = jax.jit(jax.vmap(lambda st, key: render(st.replace(state_rng=key)), in_axes=(None, 0)))
    evolve = jax.jit(jax.vmap(lambda key, st, action: step(key, st, action)[1], in_axes=(0, None, None)))
    render_states = jax.jit(jax.vmap(render))
    output = []
    for index, r in enumerate(chosen):
        print('replay', index + 1, '/', len(chosen), r['kind'], r['e'], r['t'], flush=True)
        st = D.RP.advance_to(r['shard'], r['slot'], r['t'])
        stored = D.RP.episode_fields(r['shard'], r['slot'])['observations']
        assert np.array_equal(np.asarray(render(st)), stored[r['t']].numpy()), 'factual source replay mismatch'
        factual_key = D.RP._slot_keys(r['shard'], r['slot'])[1][r['t']]
        nxt = step(factual_key, st, jnp.asarray(r['action'], jnp.int32))[1]
        assert np.array_equal(np.asarray(render(nxt)), stored[r['t'] + 1].numpy()), 'factual successor replay mismatch'
        absent = remove(st, r)
        keys = jax.random.split(jax.random.PRNGKey(6110600 + index), R)
        current = np.stack([np.asarray(render_keys(s, keys)) for s in (st, absent)])
        # Same static key leaves every pixel outside the selected source cell unchanged.
        unchanged = np.ones((63, 63), bool)
        row, col = divmod(r['cell'], 9)
        unchanged[row * 7:(row + 1) * 7, col * 7:(col + 1) * 7] = False
        assert np.array_equal(current[0, :, unchanged], current[1, :, unchanged]), 'removal changed other source pixels'
        new_keys = jax.random.split(jax.random.PRNGKey(7110600 + index), R)
        frames, masks, truths = [], [], []
        for s in (st, absent):
            future = evolve(new_keys, s, jnp.asarray(r['action'], jnp.int32))
            frames.append(np.asarray(render_states(future)))
            # Reachable region follows each branch's actual camera position.
            world_cells = np.asarray(future.player_position)[:, None] + np.stack(np.divmod(np.arange(63), 9), -1)[None] - np.array([3, 4])
            region = abs(world_cells - np.asarray(r['world'])).sum(-1) <= 1
            mob = getattr(future, r['kind'])
            rel = np.asarray(mob.position) - np.asarray(future.player_position)[:, None]
            visible = np.asarray(mob.mask) & (abs(rel[..., 0]) <= 3) & (abs(rel[..., 1]) <= 4)
            event = (visible & (abs(np.asarray(mob.position) - np.asarray(r['world'])).sum(-1) <= 1)).any(-1)
            masks.append(region)
            truths.append(event)
        frames, masks, truths = np.stack(frames), np.stack(masks), np.stack(truths)
        row_result = {'index': index, 'meta': r, 'exact_source_and_successor_replay': True,
                      'world_event_probability': truths.mean(-1).tolist(), 'world_event_truth': truths.tolist(),
                      'readings': {}}
        gap = float(truths[0].mean() - truths[1].mean())
        for name, modules in models.items():
            src = observation_readings(modules, current, r)
            dst = successor_readings(modules, frames, masks, truths, r)
            checks = {'fine_both_alternatives': min(src['fine_present_choice'], src['fine_absent_choice']) >= .75,
                      'coarse_present_below_threshold': src['coarse_present_recall'] < .75,
                      'coarse_absent_reliable': src['coarse_absent_specificity'] >= .75,
                      'forecast_world_probability_gap': gap >= .25,
                      'forecast_reader_positive': dst['sensitivity'] is not None and dst['sensitivity'] >= .75,
                      'forecast_reader_negative': dst['specificity'] is not None and dst['specificity'] >= .75}
            row_result['readings'][name] = {'source': src, 'successor': dst, 'checks': checks,
                                           'operational_source_gate': all(checks.values())}
        output.append(row_result)
        np.savez_compressed(HERE / f'pair_{index:02d}.npz', source=current, future=frames,
                            region=masks, truth=truths)
        write('rows.json', output)
        write('STATUS.json', {'phase': 'qualification', 'completed': len(output), 'total': len(chosen)})
        print('qualified source', {name: row_result['readings'][name]['operational_source_gate'] for name in models}, flush=True)
        D.RP._shard.cache_clear()
    return output


def main():
    torch.set_num_threads(2)
    started = time.time()
    write('STATUS.json', {'phase': 'source_census'})
    rows = sources()
    assert {k: sum(r['kind'] == k for r in rows) for k, _ in KINDS} == {'cows': 572, 'zombies': 582, 'skeletons': 246}
    models, pins = load_models()
    write('PINS.json', {'models': pins, 'labels_sha256': sha(LABELS),
                        'script_sha256': sha(Path(__file__)), 'plan_sha256': sha(HERE / 'PLAN.md')})
    write('STATUS.json', {'phase': 'coarse_screen', 'eligible': len(rows)})
    chosen = screen(rows, models)
    write('catalogue.json', {'eligible': rows, 'selected': chosen})
    print('selected', len(chosen), flush=True)
    results = qualify(chosen, models)
    summary = {'elapsed_seconds': time.time() - started, 'eligible': len(rows), 'selected': len(chosen),
               'by_world': {}, 'limitations': 'Source/instrument qualification only. No native forecast, full-history redundancy or fine-use verdict.'}
    for name in models:
        summary['by_world'][name] = {}
        for kind, _ in KINDS:
            rr = [r for r in results if r['meta']['kind'] == kind]
            summary['by_world'][name][kind] = {'sources': len(rr),
                'passing_source_indices': [r['index'] for r in rr if r['readings'][name]['operational_source_gate']],
                'check_pass_counts': {key: sum(r['readings'][name]['checks'][key] for r in rr)
                                      for key in rr[0]['readings'][name]['checks']} if rr else {}}
    assert not torch.cuda.is_initialized()
    write('SUMMARY.json', summary)
    write('STATUS.json', {'phase': 'complete', 'seconds': time.time() - started, 'cuda_initialized': False})
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        write('STATUS.json', {'phase': 'failed', 'error': repr(exc)})
        raise
