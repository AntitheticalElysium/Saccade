"""Frozen F3 transmission and native-use measurement; PLAN.md defines limits."""
import os
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
os.environ.setdefault('MAMBA_DETERMINISTIC', '1')
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
import argparse
import hashlib
import importlib
import json
from pathlib import Path
import subprocess
import time
import numpy as np
import torch
from saccade import data as D, model as M, train as TR
N = importlib.import_module('artifacts.experiments.20261106_fine_candidate_qualification.native')
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DEV = torch.device('cuda')
# Empty, zombie both/fine/coarse, cow fine/both/coarse.
PAIRS = [(0, 0), (1, 1), (0, 1), (1, 0), (0, 2), (2, 2), (2, 0)]
NAMES = ['empty', 'both', 'fine', 'coarse', 'cow_fine', 'natural_both']

def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def write(name, obj):
    path = HERE / name
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)

def seal():
    old = json.loads((N.HERE / 'PINS.json').read_text())['models']['f3']
    paths = [HERE / p for p in ('PLAN.md', 'build.py', 'run.py', 'analyse.py', 'bank.pt', 'BANK.json', 'catalogue.json')]
    paths += [ROOT / p for p in ('saccade/model.py', 'saccade/train.py', 'saccade/data.py', 'saccade/eval/s1.py',
        'artifacts/eda/replay.py', 'artifacts/experiments/20261106_fine_candidate_qualification/native.py',
        'artifacts/experiments/20261106_fine_candidate_qualification/PINS.json')]
    paths += [ROOT / old['checkpoint'], ROOT / old['reader']]
    # Include runtime recurrence source and installed simulator implementation.
    import mamba_ssm.modules.mamba2 as mm
    paths.append(Path(mm.__file__))
    import craftax.craftax_classic.game_logic as gl
    import craftax.craftax_classic.renderer as re
    paths += [Path(gl.__file__), Path(re.__file__)]
    files = {str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p): sha(p) for p in paths}
    assert files[old['checkpoint']] == old['sha256']
    assert files[old['reader']] == old['reader_sha256']
    write('PINS.json', {'files': files, 'world': old,
                        'git_head': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                        'torch': torch.__version__, 'created_unix': time.time()})

def check_pins():
    pins = json.loads((HERE / 'PINS.json').read_text())
    for path, value in pins['files'].items():
        assert sha(ROOT / path) == value, ('source changed', path)
    return pins

@torch.inference_mode()
def prepare(model, cfg, row, state, smoke):
    images = torch.as_tensor(row['source'], device=DEV)
    fix = torch.tensor([3, 4], device=DEV).expand(3, -1)
    with TR.autocast(DEV, cfg):
        encoded = model.perception(images, fix)
        pi = torch.tensor([x[0] for x in PAIRS], device=DEV)
        gi = torch.tensor([x[1] for x in PAIRS], device=DEV)
        P = M.Percept(encoded.p[pi], encoded.g[gi], encoded.v[:1].expand(7, -1), fix[:1].expand(7, -1))
        # Fine contrasts change g alone; NOT v, fixation, health, reward, or history.
        for b in (2, 4):
            assert torch.equal(P.p[0], P.p[b]) and torch.equal(P.v[0], P.v[b]) and torch.equal(P.fix[0], P.fix[b])
        embed = model.belief.percept_embed(P)
        tokens = model.belief.tokens(embed[:, None], state['reward'].expand(7, 1),
            state['terminated'].expand(7, 1), torch.zeros((7, 1), device=DEV, dtype=torch.long))
        y, carry = model.belief(tokens, N.expand_carry(state['carry'], 7))
        belief = y[:, 1].float()
        memory = model.belief.memory(belief)
        if smoke:
            yy, _ = model.belief(tokens, N.expand_carry(state['carry'], 7))
            assert torch.equal(y, yy), 'same-input Mamba sham changed output'
        # Commit one EMPTY current frame for ALL isolated memory conditions.
        caches = []
        for j in (0, 1):
            pp = tuple(x[j:j + 1, None] for x in P.parts())
            gen = torch.Generator(device=DEV).manual_seed(96210600 + row['index'])
            caches.append(M.context_pass(model.denoiser, pp, state['prev_action'][:, None],
                model.belief.memory(state['prior'].float())[:, None], P.fix[j:j + 1, None],
                state['cache'], cfg, gen))
        if smoke:
            # Recommitting identical input with identical RNG produces identical full K/V.
            gen = torch.Generator(device=DEV).manual_seed(96210600 + row['index'])
            cc = M.context_pass(model.denoiser, tuple(x[:1, None] for x in P.parts()),
                state['prev_action'][:, None], model.belief.memory(state['prior'].float())[:, None],
                P.fix[:1, None], state['cache'], cfg, gen)
            assert all(torch.equal(a, c) and torch.equal(b, d)
                       for (a, b), (c, d) in zip(caches[0]['kv'], cc['kv'])), 'full-cache sham differs'
    feat = {'memory': memory.float().cpu(), 'belief': belief.cpu(), 'fine': P.g.float().cpu(),
            'embedding': embed.float().cpu()}
    connectivity = {'fine_memory': N.delta(memory[2], memory[0]),
        'coarse_memory': N.delta(memory[3], memory[0]),
        'fine_carry_ssm': [N.delta(c.ssm[2], c.ssm[0]) for c in carry],
        'original_light_delta': N.delta(encoded.v, encoded.v[:1].expand_as(encoded.v))}
    return P, belief, memory, caches, feat, connectivity

@torch.inference_mode()
def heads(model, cfg, belief, parts, fix):
    P = M.Percept(*(x[:, 0] for x in parts), fix)
    with TR.autocast(DEV, cfg):
        embed = model.belief.percept_embed(P)
        h = model.outcome.features(belief, embed)
        prob = model.outcome.bin_logp(h).exp()
        values = model.outcome.bin_value.float()
        er = (prob * values).sum(-1)
        neg = prob[:, values < -.05].sum(-1)
        # Exactly marginalize the autoregressive reward -> continuation head.
        B, K = prob.shape
        expanded = h[:, None].expand(-1, K, -1).reshape(B * K, -1)
        reward = values.expand(B, -1).reshape(-1)
        death = (1 - model.outcome.cont_logit(expanded, reward).float().sigmoid()).reshape(B, K)
        death = (prob * death).sum(-1)
    return {'expected_reward': er.cpu().tolist(), 'negative_reward': neg.cpu().tolist(), 'death': death.cpu().tolist()}

@torch.inference_mode()
def creature(reader, parts, cell):
    p, _, v = parts
    # Record local selected-cell and all-visible-map presence, not HUD.
    x = torch.cat([p[:, 0].float(), v[:, 0, None].float().expand(-1, 81, -1)], -1)
    pred = reader(x)['kind'].argmax(-1)
    return {'zombie_local': (pred[:, cell] == 1).cpu().tolist(),
            'zombie_any': (pred[:, :63] == 1).any(-1).cpu().tolist()}

@torch.inference_mode()
def native(model, cfg, reader, row, belief, memory, caches, smoke):
    out, latents = [], []
    pc = cfg['perception']
    shapes = [(81, pc['periphery']['token_dim']), (9, pc['fovea']['token_dim']), (pc['lighting']['dim'],)]
    count = 4 if smoke else 16
    fix = torch.tensor([7, 1], device=DEV).expand(count, -1)
    for j, b in enumerate((0, 1, 2, 3, 4, 1)):
        cache = caches[j == 5]
        # No condition-specific visual cache in the five isolated arms.
        gen = torch.Generator(device=DEV).manual_seed(96310600 + row['index'])
        with TR.autocast(DEV, cfg):
            samples = M.sample(model.denoiser, shapes, torch.zeros((count, 1), device=DEV, dtype=torch.long),
                memory[b:b + 1, None].expand(count, -1, -1, -1), fix[:, None],
                N.expand_cache(cache, count), cfg, gen)
        scores = heads(model, cfg, belief[b:b + 1].expand(count, -1), samples, fix)
        scores.update(creature(reader, samples, row['meta']['cell']))
        out.append({'condition': NAMES[j], **scores})
        latents.append(tuple(x.float().cpu() for x in samples))
    if smoke:
        gen = torch.Generator(device=DEV).manual_seed(96310600 + row['index'])
        with TR.autocast(DEV, cfg):
            repeat = M.sample(model.denoiser, shapes, torch.zeros((count, 1), device=DEV, dtype=torch.long),
                memory[:1, None].expand(count, -1, -1, -1), fix[:, None],
                N.expand_cache(caches[0], count), cfg, gen)
        assert all(torch.equal(x.float().cpu(), y) for x, y in zip(repeat, latents[0])), 'same-input sampler sham differs'
    return out, latents

@torch.inference_mode()
def real_successors(model, cfg, reader, row, belief):
    out = []
    frames = torch.as_tensor(row['future'], device=DEV)
    for source, b in enumerate((0, 1, 5)):
        fix = torch.tensor([7, 1], device=DEV).expand(8, -1)
        with TR.autocast(DEV, cfg):
            P = model.perception(frames[source], fix)
        parts = tuple(x[:, None] for x in P.parts())
        scores = heads(model, cfg, belief[b:b + 1].expand(8, -1), parts, fix)
        scores.update(creature(reader, parts, row['meta']['cell']))
        out.append(scores)
    return out

@torch.inference_mode()
def main(smoke):
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    assert torch.cuda.is_available()
    pins = check_pins()
    rows = torch.load(HERE / 'bank.pt', map_location='cpu', weights_only=False)
    model, cfg, reader = N.load('f3')
    # N.load verifies both hashes, uses frozen weights, and changes only sampling steps.
    before = {name: value._version for name, value in model.named_parameters()}
    started = time.time()
    features, results = [], []
    (HERE / 'latents').mkdir(exist_ok=True)
    for i, row in enumerate(rows[:2] if smoke else rows):
        state = N.prefix(model, cfg, row, check=smoke)
        _, belief, memory, caches, feat, connectivity = prepare(model, cfg, row, state, smoke)
        scores, latents = native(model, cfg, reader, row, belief, memory, caches, smoke)
        real = real_successors(model, cfg, reader, row, belief)
        results.append({'index': row['index'], 'meta': row['meta'], 'native': scores,
                        'real_successor': real, 'connectivity': connectivity})
        features.append(feat)
        if not smoke:
            torch.save(latents, HERE / 'latents' / f"{row['index']:03d}.pt")
        write('smoke.json' if smoke else 'native_results.json', results)
        if i % 10 == 0 or smoke:
            print('completed', i + 1, 'elapsed', round(time.time() - started, 1), flush=True)
        write('SMOKE_STATUS.json' if smoke else 'STATUS.json', {'phase': 'running', 'completed': i + 1,
            'total': 2 if smoke else 250, 'seconds': time.time() - started})
        D.RP._shard.cache_clear()
    assert all(p._version == before[name] and p.grad is None and not p.requires_grad
               for name, p in model.named_parameters()), 'world parameters changed'
    # Every saved representation has leading axes [scene, input condition, feature...].
    torch.save({k: torch.stack([f[k] for f in features]) for k in features[0]},
               HERE / ('smoke_features.pt' if smoke else 'features.pt'))
    check_pins()
    write('SMOKE_STATUS.json' if smoke else 'STATUS.json', {'phase': 'complete',
        'scenes': len(features), 'seconds': time.time() - started, 'frozen_parameters_checked': True,
        'full_cache_held_fixed': True, 'prefix_repeat_and_sham_checked': smoke,
        'sampler_steps': cfg['edm']['sampler']['steps'], 'draws': 4 if smoke else 16,
        'pins_sha256': sha(HERE / 'PINS.json'), 'gpu': torch.cuda.get_device_name(),
        'peak_gpu_gib': torch.cuda.max_memory_allocated() / 2**30})

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--seal', action='store_true')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if args.seal:
        seal()
    else:
        main(args.smoke)
