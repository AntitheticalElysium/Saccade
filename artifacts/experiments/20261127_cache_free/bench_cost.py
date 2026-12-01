"""Matched P1 updates and steady streaming requests for C and the prior reader."""
import argparse
import gc
import importlib
import inspect
import json
from time import perf_counter

import numpy as np
import torch

from . import cache_free as C
from .cache_free import W, FR, M, DEV, TR


def suffix_for(arm,reserve,frames):
    return f'_r{reserve}_k{frames}' if arm=='c' and (reserve,frames)!=(4,8) else ''


def updates(arm, steps, repeats, micro=None,reserve=4,frames=8):
    bench = importlib.import_module('artifacts.experiments.20261126_frame_read.bench_p1')
    src = inspect.getsource(bench.main)
    src = src.replace('if arm == "memory":', 'if arm in ("memory", "c"):')
    src = src.replace('            W.install(den, parts, Bd)', '''            W.install(den, parts, Bd)
            if arm == 'c':
                C.install(den, parts)
                C.extend_pin()''')
    src = src.replace('            gen = torch.Generator(device=DEV)', '''            if arm == 'c':
                sb.K = MATCHED_FRAMES
                sb.cache = FR.empty_pin((cfg['data']['streams'],16),MATCHED_FRAMES,C.N+1,Bd)
                sb.mem.fetch = C.fetcher(sb.mem,MATCHED_RESERVE,total=MATCHED_FRAMES)
            gen = torch.Generator(device=DEV)''')
    src = src.replace('pin, motion = sb.feats(chunk, Pc, bel, den.mem_score, gen)',
                      'pin, motion = sb.feats(chunk, Pc, bel, den.mem_score, gen, **({"k":MATCHED_FRAMES,"explore":0} if arm=="c" else {}))')
    if micro is not None:
        src = src.replace('        den, sb = model.denoiser, None',
                          '        micro = MATCHED_MICRO\n        den, sb = model.denoiser, None')
    suffix = suffix_for(arm,reserve,frames) + (f'_micro{micro}' if micro is not None else '')
    ns = vars(bench).copy()
    ns.update(C=C, OUT=C.OUT / f'full_update_{steps}_{arm}{suffix}.json', WARM=2, MATCHED_MICRO=micro,
              MATCHED_RESERVE=reserve,MATCHED_FRAMES=frames)
    exec(compile(src, bench.__file__, 'exec'), ns)
    old_loss,old_pin=M.shortcut_loss,FR.empty_pin
    try:
        ns['main'](steps, arm, repeats)
    except torch.cuda.OutOfMemoryError as err:
        ns['OUT'].write_text(json.dumps({'status': 'out_of_memory', 'error': str(err)}, indent=2) + '\n')
        print('out of memory', steps, arm, flush=True)
    finally:
        M.shortcut_loss,FR.empty_pin=old_loss,old_pin


@torch.no_grad()
def streaming(arm, repeats, history,reserve=4,frames=8):
    model, cfg, parts = C.load('c' if arm == 'c' else 'native')
    den = model.denoiser
    bank = FR.FrameMemory(parts, 1, history + 1)
    rng = torch.Generator(device=DEV).manual_seed(271101)

    def random(*shape):
        return torch.randn(shape, device=DEV, generator=rng)

    px = random(history, C.N, 16)
    gx = random(history, C.G, 64)
    vx = random(history, 8)
    fix = torch.full((1, 1, 2), 4, device=DEV, dtype=torch.long)
    b = torch.zeros(1, device=DEV, dtype=torch.long)
    instant_motion = torch.tensor([[1., 0.]], device=DEV)
    pose = bank.step_code(instant_motion) * 0
    active = torch.ones(1, device=DEV, dtype=torch.bool)
    for t in range(history):
        if t % 13 == 0:
            pose = pose + bank.step_code(instant_motion)
        bank.write(torch.full_like(b, t), px[t:t + 1], vx[t:t + 1], gx[t:t + 1], fix[:, 0],
                   pose, torch.zeros(1, device=DEV), active)
    shape = ((C.N, 16), (C.G, 64), (8,))
    bel = model.belief.memory(random(1, cfg['belief']['width'])).float()
    rec = model.record.zero(1, DEV)
    memory = bel[:, None], rec[:, None]
    action = torch.zeros((1, 1), device=DEV, dtype=torch.long)
    den.motion_input = instant_motion[:, None] * 0
    fetch = C.fetcher(bank,reserve,total=frames) if arm == 'c' else C.U.candidates(bank)
    index = torch.full_like(b, history)
    cache = den.new_cache()
    with TR.autocast(DEV, cfg):
        if arm != 'c':
            for i in range(history - 8, history):
                den.place_input = W.add_time(fetch(den.mem_score, b, torch.full_like(b, i), bank.TH[b, i], bel.flatten(1), 4))
                one = px[i:i + 1, None], gx[i:i + 1, None], vx[i:i + 1, None]
                cache = M.context_pass(den, one, action, memory, fix, cache, cfg, rng)
        out = []
        for j in range(repeats + 5):
            torch.cuda.synchronize()
            start = perf_counter()
            den.place_input = W.add_time(fetch(den.mem_score, b, index, pose, bel.flatten(1), frames if arm == 'c' else 4))
            torch.cuda.synchronize()
            mid = perf_counter()
            generated = M.sample(den, shape, action, memory, fix, cache, cfg, rng)
            if arm != 'c':
                M.context_pass(den, generated, action, memory, fix, cache, cfg, rng)
            torch.cuda.synchronize()
            end = perf_counter()
            if j >= 5:
                out.append([1000 * (mid - start), 1000 * (end - mid), 1000 * (end - start)])
    result = {'history_frames': history, 'batch': 1, 'repeats': out,
              'median_ms': dict(zip(('fetch', 'sample_and_context_write', 'total'), np.median(out, 0).tolist()))}
    suffix=suffix_for(arm,reserve,frames)
    (C.OUT / f'streaming_{arm}{suffix}.json').write_text(json.dumps(result, indent=2) + '\n')
    print(result['median_ms'], flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['updates', 'stream','budget_sweep'])
    ap.add_argument('arm', choices=['native', 'memory', 'c'])
    ap.add_argument('--steps', type=int, choices=[64, 256], default=64)
    ap.add_argument('--repeats', type=int, default=3)
    ap.add_argument('--micro', type=int, choices=[2, 4, 8, 16])
    ap.add_argument('--history', type=int, default=384)
    ap.add_argument('--reserve',type=int,choices=[0,2,4],default=4)
    ap.add_argument('--frames',type=int,choices=[4,6,8],default=8)
    args = ap.parse_args()
    if args.mode == 'updates':
        updates(args.arm,args.steps,args.repeats,args.micro,args.reserve,args.frames)
    elif args.mode == 'stream':
        streaming(args.arm,args.repeats,args.history,args.reserve,args.frames)
    else:
        if args.arm!='c' or args.reserve!=0:
            ap.error('budget_sweep compares unreserved C at eight, six and four total frames')
        for steps in (64,256):
            for frames in (8,6,4):
                gc.collect();torch.cuda.empty_cache()
                updates('c',steps,args.repeats,args.micro,0,frames)
        for frames in (8,6,4):
            gc.collect();torch.cuda.empty_cache()
            old_loss,old_pin=M.shortcut_loss,FR.empty_pin
            try:
                streaming('c',30,args.history,0,frames)
            finally:
                M.shortcut_loss,FR.empty_pin=old_loss,old_pin
