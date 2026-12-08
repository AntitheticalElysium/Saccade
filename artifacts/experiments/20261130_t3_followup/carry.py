"""Interleave pinned-host and resident-carry timings with detailed phase clocks."""

from collections import defaultdict
from contextlib import contextmanager
import gc
import importlib
import json
from pathlib import Path
import time

import numpy as np
import torch


I = importlib.import_module('artifacts.experiments.20261130_t3_integrated.run')
T3 = I.T3
HERE = Path(__file__).resolve().parent
STEPS, UPDATES = 256, 6
COUNTERS = ('num_alloc_retries', 'num_sync_all_streams', 'num_device_alloc', 'num_device_free')


def run(tag, resident):
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    I.O.P.LAYERS.clear()
    T3.OUT = HERE/'run'/tag
    provider = I.RouteProvider()

    def install(model, cfg):
        mem = T3.install(model,cfg,memory_factory=I.Integrated)
        state = torch.load(I.START,map_location='cpu',mmap=True,weights_only=False)
        model.load_state_dict(state['model'])
        return mem

    pending = []
    rows = []
    last = torch.cuda.memory_stats()

    @contextmanager
    def phase(label):
        a,b = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        a.record()
        tick = time.perf_counter()
        try:
            yield
        finally:
            dt = time.perf_counter()-tick
            b.record()
            pending.append((label,a,b,dt))

    def finish(update):
        nonlocal last
        gpu,host = defaultdict(float),defaultdict(float)
        for label,a,b,dt in pending:
            gpu[label] += a.elapsed_time(b)
            host[label] += 1000*dt
        current = torch.cuda.memory_stats()
        row = {'update':update,'cuda_ms':dict(gpu),'cpu_ms':dict(host),
               'memory_events':{k:current[k]-last[k] for k in COUNTERS},
               'allocated_mib':current['allocated_bytes.all.current']/2**20,
               'reserved_mib':current['reserved_bytes.all.current']/2**20}
        rows.append(row)
        pending.clear()
        last = current

    times = T3.train(steps=STEPS,updates=UPDATES,saves=[],label='profile',install_fn=install,
                     route_provider=provider,carry_device=resident,profile_section=phase,profile_update=finish)
    for row,wall in zip(rows,times):
        row['wall_ms'] = 1000*wall
    warm = rows[1:]
    result = {'steps':STEPS,'warm_mean_ms':1000*float(np.mean(times[1:])),'rows':rows,
              'peak_alloc_mib':torch.cuda.max_memory_allocated()/2**20,
              'peak_reserved_mib':torch.cuda.max_memory_reserved()/2**20,
              'warm_events':{k:sum(x['memory_events'][k] for x in warm) for k in COUNTERS},
              'warm_mean_gpu_ms':{k:float(np.mean([x['cuda_ms'][k] for x in warm])) for k in warm[0]['cuda_ms']},
              'warm_mean_host_ms':{k:float(np.mean([x['cpu_ms'][k] for x in warm])) for k in warm[0]['cpu_ms']}}
    (HERE/f'{tag}.json').write_text(json.dumps(result,indent=2)+'\n')
    print(tag,json.dumps({k:v for k,v in result.items() if k!='rows'}),flush=True)


if __name__=='__main__':
    for tag,resident in [('host_a', False),('device',True),('host_b',False)]:
        run(tag,resident)
