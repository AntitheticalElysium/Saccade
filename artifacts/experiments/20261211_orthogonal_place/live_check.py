"""Exercise the inference writer through delayed writes, routing, resets and forks."""
import argparse
import json
import time

import torch
from saccade import model as M, train as T
from .bank import install
from .live import CodedStream
from .train_arm import OUT, HIST, load


@torch.no_grad()
def check(device):
    torch.set_num_threads(2)
    torch.manual_seed(77315)
    cfg = T.load_cfg()
    world = M.M0(cfg)
    world.load_state_dict(load(HIST/'native/weights.pt')['model'])
    mem = world.denoiser.place.to(device)
    result = {}
    for dims, steps, lanes, period in ((16, 93, 2, 29), (256, 320, 1, 273)):
        if getattr(mem, 'stable_source_tags', False):
            mem = M.M0(cfg).denoiser.place.to(device)
            mem.load_state_dict(world.denoiser.place.state_dict())
        install(mem, 'mub_min', dims)
        prefix = 8
        L = steps + prefix
        t = (torch.arange(L,device=device)-prefix).expand(lanes,-1)
        valid = t >= 0
        uid = torch.where(valid, torch.arange(1,lanes+1,device=device)[:,None], -1)
        if lanes > 1:
            uid[1,52:] = 19
        j = t.clamp_min(0)%period
        pos = torch.stack((j//17,j%17),-1)
        fix = torch.randint(1,8,(lanes,L,2),device=device)
        # Use the same quantized hidden payloads on each path.
        h = torch.randn(lanes,L,M.NT,256,device=device).bfloat16().float()
        def chunked():
            state = mem.empty(lanes,prefix,device)
            pieces = []
            for start in range(0,steps,64):
                sl = slice(start,min(L,start+prefix+64))
                run = mem.run(state,pos[:,sl],t[:,sl],fix[:,sl],uid[:,sl],valid[:,sl],prefix)
                r = [mem.chunk(s,h[:,sl],run)[:,prefix:] for s in range(len(mem.stores))]
                pieces.append(torch.stack(r,1))
                state = run.next_state()
            return torch.cat(pieces,2)
        batch = chunked()
        live = CodedStream(mem,lanes,device)
        rows, tested_fork, clocks = [], False, []
        for i in range(prefix,L):
            sl = slice(i,i+1)
            before = time.perf_counter()
            live.read(pos[:,sl],t[:,sl],uid[:,sl],fix[:,sl])
            rows.append(torch.stack(live.values,1))
            live.capture = [h[:,sl]]*len(mem.stores)
            live.commit()
            if device=='cuda':torch.cuda.synchronize()
            clocks.append(time.perf_counter()-before)
            if i == L-8:
                fork = live.fork()
                snapshot = live.coefficients.clone()
                fork.read(pos[:,i+1:i+2],t[:,i+1:i+2],uid[:,i+1:i+2],fix[:,i+1:i+2])
                assert torch.equal(live.coefficients,snapshot) and fork.coefficients.data_ptr()!=live.coefficients.data_ptr()
                tested_fork = True
        streamed = torch.cat(rows,2)
        rel = float((streamed-batch).norm()/batch.norm())
        # Online storage rounds at every write. Chunked storage rounds at chunk boundaries.
        assert rel < .025 and tested_fork,(dims,rel)
        ms = torch.tensor(clocks[10:])*1000
        result[dims]=dict(relative_read_error=rel,peak_abs=float((streamed-batch).abs().max()),bytes_per_lane=live.bank_bytes(),
                          seen=live.count.tolist(),fork_unchanged=tested_fork,median_ms=float(ms.median()),p90_ms=float(ms.quantile(.9)))
        print(dims,result[dims],flush=True)
    (OUT/f'live_check_{device}.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--device',default='cpu');check(**vars(p.parse_args()))
