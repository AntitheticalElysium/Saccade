"""Train and evaluate one-pass T3 with the exact compiled staged route."""

from collections import defaultdict
from contextlib import contextmanager
import copy
import hashlib
import importlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch


ARGS = sys.argv[1:]
if __name__ == '__main__':
    sys.argv = sys.argv[:1]
O = importlib.import_module('artifacts.experiments.20261130_t3_one_pass.train')
R = importlib.import_module('artifacts.experiments.20261130_t3_direct_index.precomputed')
T3, C = O.T3, R.C
HERE = Path(__file__).resolve().parent
START = O.HERE/'run/ramp/model_160.pt'
NATIVE = T3.OUT/'model_3000.pt'


def chunk_id(chunk, rows):
    hash_ = hashlib.blake2s(digest_size=12)
    for k in ('episode', 'ep_index', 'ts', 'valid'):
        hash_.update(np.ascontiguousarray(chunk[k][rows]).tobytes())
    return hash_.digest()


class RouteProvider:
    def __init__(self):
        self.probe = C.Compare('staged')
        self.origins = {}
        self.schedule = []

    def start(self, mem):
        self.plans = R.Plans(np.arange(T3.M.N), self.probe.offsets.device, mem.window)
        self.origins.clear()
        self.probe.history.clear()

    def add(self, mem, pos, uid, timestamps, valid):
        run = dict(pos=pos, uid=torch.as_tensor(uid, device=pos.device),
                   valid=torch.as_tensor(valid, device=pos.device), ep=uid, ts=timestamps)
        self.probe.observe(mem, run)
        for (b,t),(ident,index) in run['phase_occurrence'].items():
            base = int(timestamps[b,t]) - index
            assert self.origins.setdefault(ident, base) == base
        packet = C.cached_route(mem, run, list(run['phase_occurrence']), self.probe.world_cells,
                                self.probe.null, self.probe.local_reach, self.probe.all_cache)
        self.plans.add(run, packet, self.origins)
        return len(packet.rows)

    @torch.no_grad()
    def prepare(self, mem, stream, steps, updates, batches, spos, start):
        begin = time.perf_counter()
        saved = copy.deepcopy(stream.state())
        self.start(mem)
        n = 0
        try:
            for u in range(updates):
                chunk = stream.next(steps)
                pos = T3.positions(chunk, spos, start)
                for rows in batches:
                    self.schedule.append(chunk_id(chunk, rows))
                    n += self.add(mem,pos[rows],chunk['episode'][rows],chunk['ts'][rows],chunk['valid'][rows])
        finally:
            stream.load_state(saved)
        self.plans.freeze(build_dense=False)
        self.probe.history.clear()
        self.probe.all_cache.cache.clear()
        self.iterator = iter(self.schedule)
        self.stats = dict(routes=n, bytes=self.plans.bytes, seconds=time.perf_counter()-begin,
                          planned_microbatches=len(self.schedule), cold_mid_episode=sum(v>0 for v in self.origins.values()))
        print('compiled schedule',json.dumps(self.stats),flush=True)

    def lookup(self, chunk, rows):
        assert chunk_id(chunk,rows) == next(self.iterator), 'training stream differs from compiled schedule'
        return self.plans.lookup(chunk['episode'][rows],chunk['ts'][rows],chunk['valid'][rows])


class Integrated(O.OnePass):
    def read_tokens(self, i, values, run, ctx):
        slots = values.unflatten(-1,(T3.SLOTS,self.c))
        p = ctx.get('route')
        if p is not None and p.rows:
            with torch.autocast('cuda',enabled=False):
                aligned = C.grouped_reads(self,i,run['bank'][i]['read_factors'],p)
            slots = slots.clone()
            slots[p.lane,p.time,p.dst] = aligned
        return self.tokens(slots,run['fix'])


def train(steps, updates, path, carry='host', bank_class=None):
    T3.OUT = HERE/'run'/f'{path}_{steps}_{updates}_{carry}'
    provider = RouteProvider() if path.startswith('integrated') else None
    def install(model, cfg):
        bank = T3.install(model,cfg,memory_factory=bank_class or (Integrated if provider else O.OnePass))
        state = torch.load(START,map_location='cpu',mmap=True,weights_only=False)
        model.load_state_dict(state['model'])
        return bank
    events = defaultdict(list)

    @contextmanager
    def profile_section(name):
        a,b = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        a.record()
        try:
            yield
        finally:
            b.record()
            events[name].append((a,b))

    walls = T3.train(updates=updates,steps=steps,smoke=updates<=4,label='train',
                     saves=[updates] if updates>4 else [],install_fn=install,
                     route_provider=provider,profile_section=profile_section,carry_device=carry=='device')
    timing = {k:sum(a.elapsed_time(b) for a,b in seq[len(seq)//updates:])/1000/(updates-1)
              for k,seq in events.items()}
    bank_events = O.P.LAYERS[len(O.P.LAYERS)//updates:]
    timing['bank_layer_forward'] = sum(a.elapsed_time(b) for a,b in bank_events)/1000/(updates-1)
    clock = {'walls':walls,'warm_mean':float(np.mean(walls[1:])),'phases':timing,
             'peak_gib':torch.cuda.max_memory_allocated()/2**30,
             'plan':provider.stats if provider else None}
    (T3.OUT/'timing.json').write_text(json.dumps(clock,indent=2)+'\n')
    print(json.dumps(clock),flush=True)


class ReadParity(C.Compare):
    modes = ('staged', 'compiled')

    def __init__(self, compare_live=True):
        super().__init__('staged')
        self.modes = type(self).modes if compare_live else ('compiled',)

    @torch.autocast('cuda',enabled=False)
    def __call__(self,mem,run,_archive,_labels,choices):
        p = C.cached_route(mem,run,choices,self.world_cells,self.null,self.local_reach,self.cache)
        table = R.Plans(np.arange(T3.M.N),self.offsets.device,mem.window)
        table.add(run,p)
        table.freeze(build_dense=False)
        mask = np.zeros_like(run['ep'],dtype=bool)
        if choices:
            mask[tuple(np.asarray(choices).T)] = True
        q = table.lookup(run['ep'],run['ts'],mask)
        reads = {'compiled':C.make_reads(mem,run,q,C.grouped_reads)}
        if 'staged' in self.modes:
            reads['staged'] = C.make_reads(mem,run,p,C.grouped_reads)
        return reads


def evaluate(path, writer='clean'):
    weights = HERE/'run'/f'{path}_64_128_host/model_128.pt'
    T3.OUT = HERE/'run/eval'
    factory, label = T3.install, path
    if writer == 'noisy':
        n = importlib.import_module('artifacts.experiments.20261130_t3_writer_noise.replay')
        saved = torch.load(T3.ROOT/T3.CFG['start'],map_location='cpu',mmap=True,weights_only=False)
        T3.context_pass = n.NoisyContext('ramp',saved)
        factory, label = n.install, f'{path}_noisy'
    T3.evaluate(weights,label,read_probe=ReadParity(compare_live=writer=='clean'),install_fn=factory,
                controls=('memory','empty'))


def compare(writer='clean'):
    sources = {'integrated':HERE/'run/eval/eval_integrated.npz','native':HERE/'run/eval/eval_native.npz',
               'start':O.HERE/'run/eval/eval_end_clean.npz',
               'T3':C.HERE/'run/eval_aligned_staged.npz'}
    native_ref = 'cached_align'
    if writer=='noisy':
        sources = {'integrated':HERE/'run/eval/eval_integrated_noisy.npz','native':HERE/'run/eval/eval_native_noisy.npz',
                   'start':O.HERE/'run/eval/eval_end_noise.npz','T3':O.HERE/'run/eval/eval_start_noise.npz'}
        native_ref = 'aligned'
    arrays = {k:dict(np.load(p)) for k,p in sources.items()}
    a = arrays['integrated']
    for b in arrays.values():
        for k in ('ep','ts','count_archived','count_archived_exact_pose','count_archived_unseen_pose','count_new'):
            np.testing.assert_array_equal(a[k],b[k])
    ep = a['ep']
    draws = np.random.default_rng(301130).integers(1<<30,size=(6000,len(np.unique(ep))))
    choices = {'integrated_vs_native':('integrated','compiled','native','compiled'),
               'integrated_vs_start':('integrated','compiled','start','aligned'),
               'integrated_vs_original_T3':('integrated','compiled','T3',native_ref),
               'integrated_vs_empty':('integrated','compiled','integrated','empty'),
               'native_vs_empty':('native','compiled','native','empty'),
               'empty_integrated_vs_empty_native':('integrated','empty','native','empty'),
               'compiled_vs_native_read':('integrated','compiled','integrated','memory')}
    if writer=='clean':
        choices['compiled_vs_staged'] = ('integrated','compiled','integrated','staged')
    groups = ('full','archived','archived_exact_pose','archived_unseen_pose','s0_archived_unseen_pose','new')
    result = {tag:{g:T3.paired(arrays[x][f'{arm}/{g}'],arrays[y][f'{ref}/{g}'],ep,draws) for g in groups}
              for tag,(x,arm,y,ref) in choices.items()}
    if writer=='clean':
        result['compiled_loss_arrays_exact'] = all(np.array_equal(a[k],a[k.replace('compiled/','staged/')])
                                                    for k in a if k.startswith('compiled/'))
    (HERE/('paired.json' if writer=='clean' else 'paired_noisy.json')).write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)


if __name__ == '__main__':
    if ARGS[0]=='train':
        train(int(ARGS[1]),int(ARGS[2]),*ARGS[3:])
    elif ARGS[0]=='eval':
        evaluate(*ARGS[1:])
    elif ARGS[0]=='compare':
        compare(*ARGS[1:])
