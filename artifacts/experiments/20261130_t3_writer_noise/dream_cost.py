"""Measure the existing P1.5 sampler and finished-frame cache commit."""

import json
from pathlib import Path

import numpy as np
import torch

from saccade import model as M
from saccade import train as TR


def glimpse_commit(den, g, code, action, fix, cache, kept):
    """Encode the finished glimpse with the physical context held fixed."""
    cells = M.window(fix)
    tok = den.inp[1](g) + den.pos[cells] + den.kind[1]
    ang = torch.cat([(cells % M.GRID)[..., None] * den.f_space,
                     (cells // M.GRID)[..., None] * den.f_space], -1)
    cond = den.cond(code, action)
    time = torch.full((*tok.shape[:2], 1), float(cache['t']), device=g.device) * den.f_time
    kv = []
    for block, past in zip(den.blocks, kept):
        if block.temporal:
            tok, new = block(tok, cond, time, None, cache['kv'][len(kv)], pkv=past)
            kv.append(new)
        else:
            tok, _ = block(tok, cond, ang, pkv=past)
    return den.commit(cache, kv)


@torch.inference_mode()
def main():
    root = Path(__file__).resolve().parents[3]
    saved = torch.load(root/'artifacts/experiments/20261116_p15/run/ckpt_10.pt',
                       map_location='cpu', mmap=True, weights_only=False)
    cfg = saved['cfg']
    dev = torch.device('cuda')
    model = M.M0(cfg).to(dev).eval()
    model.load_state_dict(saved['model'])
    del saved
    den = model.denoiser
    report = {}
    for batch in (1, 16):
        fix = torch.full((batch, 1, 2), 4, dtype=torch.long, device=dev)
        action = torch.zeros(batch, 1, dtype=torch.long, device=dev)
        gen = torch.Generator(device=dev).manual_seed(291130)
        frame = torch.zeros(batch, 1, 63, 63, 3, dtype=torch.uint8, device=dev)
        cache = den.new_cache()
        with TR.autocast(dev, cfg):
            obs = model.perception(frame, fix).parts()
            dims = [x.shape[2:] for x in obs]
            bit = model.belief.memory(torch.zeros(batch, 1, cfg['belief']['width'], device=dev))
            mem = (bit, model.record.zero(batch, dev)[:, None]) if model.record is not None else bit
            samples, commits = [], []
            for _ in range(44):
                a,b,c = [torch.cuda.Event(enable_timing=True) for j in range(3)]
                a.record()
                scene = M.sample(den, dims, action, mem, fix, cache, cfg, gen)
                b.record()
                cache = M.context_pass(den, scene, action, mem, fix, cache, cfg, gen)
                c.record()
                samples.append((a,b))
                commits.append((b,c))
            torch.cuda.synchronize()
        denoise, context = [float(np.median([a.elapsed_time(b) for a,b in rows[12:]]))
                            for rows in (samples, commits)]
        full_rows, reuse_rows = [], []
        max_diff = 0.
        equal_frames = 0
        full_cache = cache
        step = den.step
        capture = {}

        def capture_step(x, code, *args, **kw):
            if len(args) == 5:
                capture.update(inputs=x, kept=args[-1])
            return step(x, code, *args, **kw)

        den.step = capture_step
        try:
            k, z = den.k_max, cfg['edm']['shortcut']['context_signal']
            code = torch.full((batch, 1), M.shortcut_code(z, k.bit_length()-1, k), device=dev)
            with TR.autocast(dev, cfg):
                for _ in range(24):
                    scene = M.sample(den, dims, action, mem, fix, full_cache, cfg, gen)
                    p, _, v = capture['inputs']
                    g = scene[1] * (z/k) + torch.randn(scene[1].shape, device=dev, generator=gen) * (1-z/k)
                    a,b,c = [torch.cuda.Event(enable_timing=True) for j in range(3)]
                    a.record()
                    _, fresh = step((p, g, v), code, action, mem, fix, full_cache)
                    ref_cache = den.commit(full_cache, fresh)
                    b.record()
                    candidate = glimpse_commit(den, g, code, action, fix, full_cache, capture['kept'])
                    c.record()
                    errors = [float((ref.float() - alt.float()).abs().max())
                              for x,y in zip(ref_cache['kv'], candidate['kv']) for ref,alt in zip(x,y)]
                    max_diff = max(max_diff, *errors)
                    equal_frames += int(max(errors) == 0.)
                    full_cache = ref_cache
                    full_rows.append((a,b))
                    reuse_rows.append((b,c))
                torch.cuda.synchronize()
        finally:
            den.step = step
        full_shared, reuse_shared = [float(np.median([a.elapsed_time(b) for a,b in rows[8:]]))
                                     for rows in (full_rows, reuse_rows)]
        report[str(batch)] = {'sample_ms_per_batch_frame': denoise, 'commit_ms_per_batch_frame': context,
                              'commit_fraction': context/(denoise+context),
                              'matched_inputs_full_commit_ms': full_shared,
                              'matched_inputs_glimpse_commit_ms': reuse_shared,
                              'matched_inputs_cache_max_difference': max_diff,
                              'matched_inputs_exact_cache_steps': [equal_frames, len(full_rows)]}
    dest = Path(__file__).resolve().parent
    (dest/'dream_timing.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
