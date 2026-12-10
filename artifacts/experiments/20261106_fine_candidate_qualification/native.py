"""Frozen native forecast/fine-content test. NATIVE_PLAN.md defines interpretation."""
import os
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
os.environ.setdefault('MAMBA_DETERMINISTIC', '1')
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')

import argparse
import copy
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from saccade import data as D, model as M, train as TR
from saccade.eval import s1 as S

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DEV = torch.device('cuda')
CONDITIONS = ['present_focus', 'removed_focus', 'present_off', 'removed_off',
              'present_with_removed_fine', 'removed_with_present_fine']


def write(name, value):
    p = HERE / name
    tmp = p.with_suffix(p.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    tmp.replace(p)


def delta(a, b):
    d = a.float() - b.float()
    return {'equal': torch.equal(a, b), 'rms': float(d.square().mean().sqrt()), 'max': float(d.abs().max())}


def expand_carry(carry, n):
    return tuple(M.MambaCarry(c.conv.expand(n, *c.conv.shape[1:]).contiguous(),
                             c.ssm.expand(n, *c.ssm.shape[1:]).contiguous()) for c in carry)


def expand_cache(cache, n):
    return {'t': cache['t'], 'kv': [(k.expand(n, *k.shape[1:]).contiguous(),
                                   v.expand(n, *v.shape[1:]).contiguous()) for k, v in cache['kv']]}


def load(name):
    pins = json.loads((HERE / 'PINS.json').read_text())['models'][name]
    ckpt = ROOT / pins['checkpoint']
    assert TR.file_sha256(ckpt) == pins['sha256']
    assert TR.file_sha256(ROOT / pins['reader']) == pins['reader_sha256']
    saved = torch.load(ckpt, map_location='cpu', weights_only=False, mmap=True)
    cfg = copy.deepcopy(saved['cfg'])
    assert cfg['denoiser']['factorised']
    model = M.M0(cfg).to(DEV).eval().requires_grad_(False)
    model.load_state_dict(saved['model'])
    reader = S.load_reader(ROOT / pins['reader'], ckpt, DEV)
    cfg['edm']['sampler']['steps'] = 16
    del saved
    return model, cfg, reader


@torch.inference_mode()
def prefix(model, cfg, row, check=False):
    r, t = row['meta'], row['meta']['t']
    fields = D.RP.episode_fields(r['shard'], r['slot'])
    ep = D.Episode(r['shard'], r['slot'], len(fields['actions_taken']), '')
    rng = np.random.default_rng([cfg['p1']['monitor']['fixed_fixation_seed'], r['shard'], r['slot']])
    fixes = [D.fixation_prior(rng, ()) for _ in range(t + 1)]
    records = [[(0, 1, j, *fixes[j]) for j in range(t + 1)]]
    c = TR.tensors(D.gather([ep], records), DEV)
    with TR.autocast(DEV, cfg):
        blocks = [model.perception(c['frames'][:, a:min(a + 64, t)], c['fixation'][:, a:min(a + 64, t)])
                  for a in range(0, t, 64)]
        P = M.Percept(*(torch.cat([b.parts()[i] for b in blocks], 1) for i in range(3)), c['fixation'][:, :t])
        tokens = model.belief.tokens(model.belief.percept_embed(P), c['reward'][:, :t],
                                    c['terminated'][:, :t], c['action'][:, :t])
        carry = model.belief.initial(1, DEV)
        # S1's native inference form: one causal full-prefix call. Rechunking
        # changes BF16 rounding; it is unnecessary here and adds another axis.
        y, carry = model.belief(tokens, carry)
        priors = torch.cat([torch.zeros_like(y[:, :1]), y[:, 1::2]], 1)
        check_result = None
        if check:
            second = model.belief.initial(1, DEV)
            yy, second = model.belief(tokens, second)
            err = delta(y, yy)
            assert err['equal'], ('prefix repeat disagreement', err)
            assert all(torch.equal(a.ssm, b.ssm) and torch.equal(a.conv, b.conv)
                       for a, b in zip(carry, second)), 'prefix repeat changed carry'
            check_result = err
        cache = model.denoiser.new_cache()
        gen = torch.Generator(device=DEV).manual_seed(9611000 + row['index'])
        for f in range(t - 7, t):
            cache = M.context_pass(model.denoiser, tuple(x[:, f:f + 1] for x in P.parts()),
                c['prev_action'][:, f:f + 1], model.belief.memory(priors[:, f])[:, None],
                c['fixation'][:, f:f + 1], cache, cfg, gen)
    assert priors.shape[1] == t + 1
    return {'carry': carry, 'prior': priors[:, t], 'cache': cache, 'repeat_check': check_result,
            'reward': c['reward'][:, t], 'terminated': c['terminated'][:, t],
            'prev_action': c['prev_action'][:, t]}


@torch.inference_mode()
def confirm(model, cfg, reader, row, state):
    frames = torch.as_tensor(row['source'], device=DEV)
    n = frames.shape[1]
    x = frames.reshape(-1, 63, 63, 3)
    r = row['meta']
    focus = torch.tensor([min(7, max(1, r['cell'] // 9)), min(7, max(1, r['cell'] % 9))], device=DEV)
    fix = focus.expand(len(x), -1)
    with TR.autocast(DEV, cfg):
        P = model.perception(x, fix)
        cells = M.window(fix)
        rec = model.pixels(model.tsp.reconstruct(P.g, P.v, cells), P.v, cells)[0]
        tsp = model.pixels(model.tsp.predict(state['prior'].expand(len(x), -1), P.p, P.v, cells), P.v, cells)[0]
    coarse = reader(torch.cat([P.p[:, r['cell']].float(), P.v.float()], -1))['kind'].argmax(-1).reshape(2, n)
    slot = int((cells[0] == r['cell']).nonzero()[0, 0])
    target = M.cell_pixels(M.crop(x, fix))[:, slot].float().reshape(2, n, -1)
    mask = target[0] != target[1]
    result = {'coarse_present_recall': float((coarse[0] == r['ky']).float().mean()),
              'coarse_absent_specificity': float((coarse[1] != r['ky']).float().mean()), 'renders': n}
    for key, mean in [('fine', rec), ('tsp', tsp)]:
        decoded = ((mean[:, slot].float() + 1) * 127.5).reshape(2, n, -1)
        errors = ((decoded[:, None] - target[None]).square() * mask[None, None]).sum(-1) / mask.sum(-1)[None, None]
        choices = errors.argmin(1)
        result[key] = {'present_choice': float((choices[0] == 0).float().mean()),
                       'absent_choice': float((choices[1] == 1).float().mean()), 'choices': choices.cpu().tolist()}
    # Re-read true simulator successors in the same production precision/instrument.
    future = torch.as_tensor(row['future'], device=DEV).reshape(-1, 63, 63, 3)
    with TR.autocast(DEV, cfg):
        F = model.perception(future, torch.tensor([7, 1], device=DEV).expand(len(future), -1))
    event, _ = read_event(reader, F.parts(), row, time_axis=False)
    result['real_successor_reader_event'] = event.reshape(2, -1).float().mean(-1).cpu().tolist()
    result['real_world_event'] = row['truth'].mean(-1).tolist()
    return result


@torch.inference_mode()
def prepare(model, cfg, row, state, render_index, sham=False):
    r = row['meta']
    frame = torch.as_tensor(row['source'][:, render_index], device=DEV)
    focus = [min(7, max(1, r['cell'] // 9)), min(7, max(1, r['cell'] % 9))]
    off = [focus[0], 1 if r['cell'] % 9 >= 4 else 7]
    assert r['cell'] not in M.window(torch.tensor([off]))[0].tolist()
    count = 6 if row['role'] == 'primary' else 2
    branch = torch.tensor([0, 1, 0, 1, 0, 1][:count], device=DEV)
    fixes = torch.tensor([focus, focus, off, off, focus, focus][:count], device=DEV)
    with TR.autocast(DEV, cfg):
        P = model.perception(frame[branch], fixes)
        if count == 6:
            g = P.g.clone()
            g[4], g[5] = (P.g[0], P.g[1]) if sham else (P.g[1], P.g[0])
            P = M.Percept(P.p, g, P.v, P.fix)
        embed = model.belief.percept_embed(P)
        tokens = model.belief.tokens(embed[:, None], state['reward'].expand(count, 1),
                state['terminated'].expand(count, 1), torch.full((count, 1), r['action'], device=DEV))
        y, carry = model.belief(tokens, expand_carry(state['carry'], count))
        memory = model.belief.memory(y[:, 1].float())
        cache = expand_cache(state['cache'], count)
        gen = torch.Generator(device=DEV).manual_seed(9711000 + 100 * row['index'] + render_index)
        sc = cfg['edm']['inference_context_sigma']
        xs = tuple(x[:, None] + sc * torch.randn((1, 1, *x.shape[1:]), generator=gen, device=DEV) for x in P.parts())
        _, _, cin, cn = M.precondition(torch.full((count, 1), sc, device=DEV), cfg['edm']['sigma_data'])
        _, new = model.denoiser.step(tuple(M._bcast(cin, x) * x for x in xs), cn,
            state['prev_action'].expand(count, 1), model.belief.memory(state['prior'].float())[:, None].expand(count, -1, -1, -1),
            fixes[:, None], cache)
        stages = {}
        if count == 6:
            for a, b in [(0, 4), (1, 5)]:
                assert torch.equal(P.p[a], P.p[b]) and torch.equal(P.v[a], P.v[b]) and torch.equal(fixes[a], fixes[b])
                for k, v in new:
                    assert torch.equal(k[a, model.denoiser.phys], k[b, model.denoiser.phys]), 'fine leaked into physical K'
                    assert torch.equal(v[a, model.denoiser.phys], v[b, model.denoiser.phys]), 'fine leaked into physical V'
                stages[f'{a}_{b}'] = {'embed': delta(embed[a], embed[b]), 'predicted': delta(y[a, 1], y[b, 1]),
                    'memory': delta(memory[a], memory[b]), 'carry_ssm': [delta(c.ssm[a], c.ssm[b]) for c in carry],
                    'physical_kv_identical': True}
                if sham:
                    assert torch.equal(embed[a], embed[b]) and torch.equal(memory[a], memory[b]), 'sham changed belief'
        cache = model.denoiser.commit(cache, new)
    return cache, memory, stages


@torch.inference_mode()
def read_event(reader, parts, row, time_axis=True):
    p, _, v = parts
    if time_axis:
        p, v = p[:, 0], v[:, 0]
    cells = torch.as_tensor(np.flatnonzero(row['region']), device=DEV)
    p = p[:, cells].float()
    v = v[:, None].float().expand(-1, len(cells), -1)
    logits = reader(torch.cat([p, v], -1))['kind']
    return (logits.argmax(-1) == row['meta']['ky']).any(-1), logits.softmax(-1)[..., row['meta']['ky']].max(-1).values


@torch.inference_mode()
def sample_conditions(model, cfg, reader, row, cache, memory, render_index, draws, artifact_prefix=None):
    out = []
    pc = cfg['perception']
    shapes = [(81, pc['periphery']['token_dim']), (9, pc['fovea']['token_dim']), (pc['lighting']['dim'],)]
    for condition in range(len(memory)):
        events, scores, checksums, raw = [], [], [], []
        one = {'t': cache['t'], 'kv': [(k[condition:condition + 1], v[condition:condition + 1]) for k, v in cache['kv']]}
        for start in range(0, draws, 16):
            n = min(16, draws - start)
            gen = torch.Generator(device=DEV).manual_seed(9811000 + 10000 * row['index'] + 100 * render_index + start)
            with TR.autocast(DEV, cfg):
                parts = M.sample(model.denoiser, shapes, torch.full((n, 1), row['meta']['action'], device=DEV),
                    memory[condition:condition + 1, None].expand(n, -1, -1, -1),
                    torch.tensor([7, 1], device=DEV).expand(n, 1, 2), expand_cache(one, n), cfg, gen)
            event, score = read_event(reader, parts, row)
            events.extend(event.cpu().tolist())
            scores.extend(score.cpu().tolist())
            checksums.append(hashlib.sha256(parts[0].float().cpu().numpy().tobytes()).hexdigest())
            if artifact_prefix is not None:
                raw.append(tuple(x.float().cpu() for x in parts))
        artifact = None
        if artifact_prefix is not None:
            path = HERE / 'native_latents' / f'{artifact_prefix}_condition{condition}.pt'
            path.parent.mkdir(exist_ok=True)
            torch.save(tuple(torch.cat([r[i] for r in raw]) for i in range(3)), path)
            artifact = str(path.relative_to(ROOT))
        out.append({'condition': CONDITIONS[condition], 'events': events, 'scores': scores, 'latent_artifact': artifact,
                    'physical_output_hashes': checksums, 'event_rate': float(np.mean(events)), 'score_mean': float(np.mean(scores))})
    return out


def check_pins():
    pins = json.loads((HERE / 'NATIVE_PINS.json').read_text())
    for rel, expected in pins['files'].items():
        assert TR.file_sha256(ROOT / rel) == expected, ('changed native source', rel)
    return pins


@torch.inference_mode()
def main(smoke):
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    assert torch.cuda.is_available()
    torch.cuda.reset_peak_memory_stats()
    pins = check_pins()
    bank = torch.load(HERE / 'native_sources.pt', map_location='cpu', weights_only=False)
    out, confirmations = [], []
    started = time.time()
    worlds = ['f3'] if smoke else ['f2', 'f3']
    for world in worlds:
        model, cfg, reader = load(world)
        rows = [r for r in bank if r['index'] == 20] if smoke else bank
        for counter, row in enumerate(rows):
            state = prefix(model, cfg, row, check=counter == 0)
            conf = confirm(model, cfg, reader, row, state)
            confirmations.append({'world': world, 'index': row['index'], 'meta': row['meta'], 'confirmation': conf})
            keys = range(1 if smoke or row['role'] == 'control' else 4)
            for render_index in keys:
                cache, memory, stages = prepare(model, cfg, row, state, render_index)
                draws = 4 if smoke else (64 if row['role'] == 'primary' else 32)
                result = sample_conditions(model, cfg, reader, row, cache, memory, render_index, draws,
                    artifact_prefix=None if smoke else f'{world}_source{row["index"]}_key{render_index}')
                entry = {'world': world, 'index': row['index'], 'meta': row['meta'], 'role': row['role'],
                         'render_index': render_index,
                         'sampler': {k: str(v) if isinstance(v, float) and not math.isfinite(v) else v
                                     for k, v in cfg['edm']['sampler'].items()},
                         'stages': stages, 'draws': result,
                         'prefix_repeat_check': state['repeat_check']}
                out.append(entry)
                if smoke:
                    scache, smemory, _ = prepare(model, cfg, row, state, render_index, sham=True)
                    sham = sample_conditions(model, cfg, reader, row, scache, smemory, render_index, draws)
                    assert sham[0]['physical_output_hashes'] == sham[4]['physical_output_hashes'], 'sham changed physical sample'
                    assert sham[1]['physical_output_hashes'] == sham[5]['physical_output_hashes'], 'sham changed physical sample'
                    entry['sham_samples_bitwise_identical'] = True
                write('native_smoke.json' if smoke else 'native_results.json', out)
                write('native_smoke_confirmation.json' if smoke else 'native_confirmation.json', confirmations)
                if not smoke:
                    write('NATIVE_STATUS.json', {'phase': 'running', 'world': world, 'source': row['index'],
                                               'render_index': render_index, 'completed_units': len(out)})
                print(world, row['role'], row['index'], 'key', render_index,
                      {v['condition']: round(v['event_rate'], 4) for v in result}, flush=True)
            D.RP._shard.cache_clear()
        del model, reader
        torch.cuda.empty_cache()
    status = {'phase': 'complete', 'smoke': smoke, 'seconds': time.time() - started, 'units': len(out),
              'peak_gpu_gib': torch.cuda.max_memory_allocated() / 2**30,
              'native_pins_sha256': TR.file_sha256(HERE / 'NATIVE_PINS.json'),
              'torch_version': torch.__version__, 'gpu': torch.cuda.get_device_name()}
    write('NATIVE_SMOKE_STATUS.json' if smoke else 'NATIVE_STATUS.json', status)
    print(json.dumps(status), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    try:
        main(args.smoke)
    except Exception as exc:
        write('NATIVE_SMOKE_STATUS.json' if args.smoke else 'NATIVE_STATUS.json', {'phase': 'failed', 'error': repr(exc)})
        raise
