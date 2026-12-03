"""Outputs of the 63 x 63 (7 px cell) path on CPU, saved before the cell size becomes config, to check the 7 px path stays
bit-equal: perception, the pixel heads (TSP predict, reconstruct, scale) and a denoiser forward, on P1.5's weights and
real Craftax frames. python -m ...reference save | check"""
import sys
from pathlib import Path

import numpy as np
import torch

from saccade import data as D, model as M

HERE = Path(__file__).resolve().parent
P15 = HERE.parents[1] / '20261116_p15/run/ckpt_10.pt'


def outputs():
    torch.manual_seed(0)
    saved = torch.load(P15, map_location='cpu', weights_only=False)
    cfg = saved['cfg']
    model = M.M0(cfg)
    model.load_state_dict(saved['model'])
    model.eval()
    eps = sorted(D.load_split(cfg)['dev'], key=lambda e: e.T)[100:102]
    chunk = D.Streams(eps, 2, 8, seed=3).next(24)
    frames, fix = torch.as_tensor(chunk['frames']), torch.as_tensor(chunk['fixation'])
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        pc = model.perception(frames, fix)
        cells = M.window(fix)
        belief = torch.randn(*fix.shape[:2], cfg['belief']['width'], generator=g)
        tsp = model.pixels(model.tsp.predict(belief, pc.p, pc.v, cells), pc.v, cells)
        rec = model.pixels(model.tsp.reconstruct(pc.g, pc.v, cells), pc.v, cells)
        code = torch.randint(0, 9, fix.shape[:2], generator=g)
        mem = model.belief.memory(belief)
        rin = torch.randn(*fix.shape[:2], 81, M.Record.size(cfg), generator=g)
        den = model.denoiser(pc.parts(), (code, code), torch.as_tensor(chunk['prev_action']), (mem, rin), fix,
                             torch.as_tensor(chunk['episode']), torch.as_tensor(chunk['valid']))
    return {'p': pc.p, 'g': pc.g, 'v': pc.v, 'tsp_mean': tsp[0], 'tsp_scale': tsp[1], 'rec_mean': rec[0], 'rec_scale': rec[1],
            'den_p': den[0], 'den_g': den[1], 'den_v': den[2], 'crop': M.crop(frames, fix), 'cell_pixels': M.cell_pixels(M.crop(frames, fix))}


if __name__ == '__main__':
    out = outputs()
    if sys.argv[1] == 'save':
        torch.save(out, HERE / 'reference_63.pt')
        print({k: tuple(v.shape) for k, v in out.items()})
    else:
        ref = torch.load(HERE / 'reference_63.pt')
        print({k: bool(torch.equal(ref[k], out[k])) for k in ref})
