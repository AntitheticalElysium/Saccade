"""Bounded full-M0 2x2 mean-teacher intervention. See PLAN.md; never edits canonical code."""
import os
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
os.environ.setdefault('OMP_NUM_THREADS', '4')
import argparse
import hashlib
import importlib
import json
import time
from pathlib import Path
import numpy as np
import torch
from saccade import data as D, model as M, train as TR

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
BASE = ROOT/'artifacts/experiments/20261030_p1_guided/run/ckpt_05.pt'
FT = importlib.import_module('artifacts.experiments.20261030_fovea_placement.finetune')
M05 = importlib.import_module('artifacts.experiments.20261030_m05_guided_fovea.finetune')
DEV = torch.device('cuda')


def losses(model, chunk, carry, cache, targets, cfg, arm):
    captured = []
    h = model.pixels.register_forward_hook(lambda m, x, y: captured.append(y))
    try:
        terms, carry, cache = TR.p1_losses(model, chunk, carry, cache, targets, cfg)
    finally:
        h.remove()
    assert len(captured) == 2 and 'noise' in terms
    P = cfg['data']['context_prefix']
    pix = M.cell_pixels(M.crop(torch.as_tensor(chunk['frames'][:, P:], device=DEV),
                             torch.as_tensor(chunk['fixation'][:, P:], device=DEV)))
    for name, form, (mu, scale) in zip(('tsp', 'rec'), arm, captured):
        if form == 'N':
            terms[name] = M.pixel_nll(mu, scale.detach(), pix).mean()
    return terms, carry, cache


def group(name):
    if name.startswith('perception.'):
        return 'fovea' if name.startswith('perception.fovea.') else 'lighting' if name.startswith('perception.light.') else 'periphery'
    return name.split('.')[0]


def parity(model, ck, chunk, targets, cfg):
    small = D.select(chunk, np.arange(2))
    rng = [torch.get_rng_state(), torch.cuda.get_rng_state()]
    grads, vals = [], []
    for wrap in (False, True):
        model.zero_grad(set_to_none=True)
        torch.set_rng_state(rng[0]); torch.cuda.set_rng_state(rng[1])
        fn = losses if wrap else TR.p1_losses
        args = (model, small, M.carry_rows(ck['carry'], np.arange(2)), ck['cache'][:2], targets, cfg)
        terms, _, _ = fn(*args, 'MM') if wrap else fn(*args)
        (model.harmoniser(TR.groups(terms))+terms['noise']).backward()
        vals.append({k:float(v.detach()) for k,v in terms.items()})
        grads.append({n:p.grad.detach().cpu().clone() for n,p in model.named_parameters() if p.grad is not None})
        del terms
    assert vals[0] == vals[1]
    assert grads[0].keys() == grads[1].keys()
    worst = max(float((grads[0][n]-grads[1][n]).abs().max()) for n in grads[0])
    assert worst == 0, worst
    model.zero_grad(set_to_none=True)
    torch.set_rng_state(rng[0]); torch.cuda.set_rng_state(rng[1])
    return dict(terms_equal=True, full_gradient_max_abs=worst, parameters_with_gradient=len(grads[0]))


def run(arm, updates):
    out = HERE/arm
    out.mkdir(exist_ok=True)
    assert not (out/'endpoint.pt').exists(), 'Never overwrite a completed fork'
    ck = torch.load(BASE, weights_only=False, map_location=DEV)
    cfg = ck['cfg']; assert cfg['heads']['pixel_decoder']['mean_loss'] == 'faithful'
    split = D.load_split(cfg)
    targets = np.load(ROOT/cfg['p1']['out_dir']/'targets/change_targets.npy', mmap_mode='r')
    place = np.load(M05.PLACE)
    streams = FT.GuidedStreams(split['train'], 16, 8, seed=ck['world_seed'],
                               targets_offsets=D.frame_offsets(split['train']), place=place)
    streams.load_state(ck['streams'])
    model = M.M0(cfg).to(DEV); model.load_state_dict(ck['model']); model.train()
    model.denoiser.checkpoint = True
    o = cfg['optimizer']
    opt = torch.optim.AdamW(model.param_groups(), lr=o['lr'], betas=tuple(o['betas']), eps=o['eps'])
    opt.load_state_dict(ck['opt'])
    carry, cache = ck['carry'], ck['cache']
    torch.set_rng_state(ck['rng']['cpu'].cpu()); torch.cuda.set_rng_state(ck['rng']['cuda'].cpu())
    first_state = streams.state()
    chunk = streams.next(64)
    check = parity(model, ck, chunk, targets, cfg)
    streams.load_state(first_state)
    torch.set_rng_state(ck['rng']['cpu'].cpu()); torch.cuda.set_rng_state(ck['rng']['cuda'].cpu())
    frames0 = ck['state']['frames']
    ident = dict(arm=arm, base_sha256=TR.file_sha256(BASE), updates=updates, steps=64, streams=16,
                 start_frames=frames0, parity=check,
                 source_sha256={str(p.relative_to(ROOT)):TR.file_sha256(p) for p in
                     (Path(__file__), HERE/'PLAN.md', ROOT/'saccade/train.py', ROOT/'saccade/model.py',
                      ROOT/'saccade/data.py', Path(FT.__file__), M05.PLACE)})
    (out/'identity.json').write_text(json.dumps(ident, indent=2))
    del ck
    batch_hash, rng_hash = hashlib.sha256(), hashlib.sha256()
    start = time.monotonic()
    total_frames = 0
    with (out/'log.jsonl').open('w') as log:
        for step in range(updates):
            chunk = streams.next(64)
            for k in sorted(chunk):
                batch_hash.update(k.encode()); batch_hash.update(np.ascontiguousarray(chunk[k]).tobytes())
            rng_hash.update(torch.get_rng_state().numpy().tobytes())
            rng_hash.update(torch.cuda.get_rng_state().cpu().numpy().tobytes())
            factor = TR.lr_factor(frames0+total_frames, cfg)
            for g in opt.param_groups:
                g['lr'] = o['lr']*g['lr_scale']*factor
            opt.zero_grad(set_to_none=True)
            terms, cnew, cache_new = losses(model, chunk, carry, cache, targets, cfg, arm)
            loss = model.harmoniser(TR.groups(terms))+terms['noise']
            if not torch.isfinite(loss):
                raise RuntimeError('nonfinite total loss')
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), o['grad_clip']))
            before = {n:p.detach().clone() for n,p in model.named_parameters()} if step in (0, updates-1) else None
            opt.step()
            delta = {}
            if before is not None:
                for n,p in model.named_parameters():
                    g = group(n)
                    delta[g] = delta.get(g, 0.)+float((p.detach()-before[n]).float().square().sum())
                delta = {g:v**.5 for g,v in delta.items()}
                del before
            M.carry_put(carry, np.arange(16), cnew)
            cache[:] = cache_new
            total_frames += int(chunk['valid'][:, 8:].sum())
            row = dict(step=step+1, frames=total_frames, lr=o['lr']*factor, grad_norm=gn,
                       clip_multiplier=min(1.,o['grad_clip']/(gn+1e-6)), update_norms=delta,
                       sigma=model.harmoniser.log_sigma.detach().exp().tolist(),
                       **{k:float(v.detach()) for k,v in terms.items()})
            log.write(json.dumps(row)+'\n'); log.flush()
            del terms, loss, cnew, cache_new
            if step % 32 == 0 or step == updates-1:
                print(arm, step+1, 'elapsed', round(time.monotonic()-start,1), 'grad', gn,
                      'peak GiB', torch.cuda.max_memory_allocated()/2**30, flush=True)
            if time.monotonic()-start > 600:
                raise RuntimeError('Predeclared 10-minute per-arm limit')
    ident.update(frames=total_frames, seconds=time.monotonic()-start, batches_sha256=batch_hash.hexdigest(),
                 rng_sequence_sha256=rng_hash.hexdigest(), peak_gib=torch.cuda.max_memory_allocated()/2**30)
    torch.save(dict(model=model.state_dict(), cfg=cfg, identity=ident), out/'endpoint.pt')
    (out/'identity.json').write_text(json.dumps(ident, indent=2))
    print('DONE', json.dumps(ident), flush=True)


if __name__ == '__main__':
    a = argparse.ArgumentParser(); a.add_argument('arm', choices=['MM','NM','MN','NN']); a.add_argument('--updates',type=int,default=256)
    args = a.parse_args(); torch.set_num_threads(4); run(args.arm, args.updates)
