"""Timed cold starts and the matched four-store fine-tune."""

from collections import defaultdict
from contextlib import contextmanager
import importlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn


ARGS = sys.argv[1:]
if __name__ == '__main__':
    sys.argv = sys.argv[:1]
M = importlib.import_module('artifacts.experiments.20261130_t3_matched.run')
S = importlib.import_module('artifacts.experiments.20261201_t3_supported_read.support')
F = importlib.import_module('artifacts.experiments.20261130_t3_integrated.bank')
T3, C, O = M.T3, M.C, M.I.O
HERE = Path(__file__).resolve().parent
REFERENCE = HERE.parent/'20261201_t3_supported_read/run'
CHECKPOINTS = (500,1000,2000,3000)


class SupportedShards(M.Shards):
    def start(self,mem):
        super().start(mem)
        self.written = S.WrittenViews()

    def compile(self,u):
        self.support = []
        super().compile(u)
        self.native = iter(self.support)

    @torch.autocast('cuda',enabled=False)
    def add(self,mem,pos,uid,ts,valid):
        phase = (pos.float() @ mem.code.T).cpu().numpy()
        p = T3.CTX_P
        write = valid.copy()
        write[:,:p] = False  # the P1.5 prefix is visible to perception and never initially in T3
        z = self.written.supported(phase,uid,ts,write,mem.window+1)
        for b,t in zip(*np.nonzero(valid[:,:p])):
            first = self.written.first.get(int(uid[b,t]),{}).get(phase[b,t].tobytes())
            z[b,t] = first is not None and first<=int(ts[b,t])-mem.window-1
        self.support.append(z)
        return super().add(mem,pos,uid,ts,valid)

    def lookup(self,chunk,rows):
        packet = super().lookup(chunk,rows)
        packet.native_supported = torch.as_tensor(next(self.native),device=T3.DEV)
        return packet


class ReadIn(nn.Module):
    def __init__(self,bank):
        super().__init__()
        self.out, self.gate = bank.out, bank.gate


class Grouped(O.OnePass):
    def __init__(self,den,cfg,stores,precision='fp64',track=False,context=False):
        super().__init__(den,cfg)
        self.store_count = stores
        self.group_width = len(self.banks)//stores
        self.writers = tuple(range(0,len(self.banks),self.group_width))
        for i,bank in enumerate(self.banks):
            if i not in self.writers:
                self.banks[i] = ReadIn(bank)
        self.measure_layers = track
        self.precision, self.solve_calls = precision, 0
        world = T3.PL.load()['calib'].world.to(T3.DEV)
        self.world_cells = torch.nonzero(world,as_tuple=True)[0]
        if context:
            self.setup_context(den)

    def setup_context(self,den):
        S.D.AlignedWrites.setup(self,den)
        self.written = S.WrittenViews()

    def store_slot(self,i):
        return i//self.group_width

    def writer(self,i):
        return self.writers[self.store_slot(i)]

    def empty(self,n):
        state = super().empty(n)
        self.last_carry_bytes = sum(t.nbytes for t in state.values())
        return state

    def weight(self,i,vals):
        scale = self.run.get('extended_scale') if self.run is not None else None
        base = T3.Memory.weight(self,i,vals)
        return base*scale if scale is not None else base

    def whiten(self,lower,key_rhs,value_rhs):
        if self.precision=='value32':
            return F.value_float(lower,key_rhs,value_rhs)
        return super().whiten(lower,key_rhs,value_rhs)

    def solve(self,*args,**kwargs):
        self.solve_calls += 1
        return super().solve(*args,**kwargs)

    def prepare_scored(self,run,ctx):
        tag = ctx['route']
        mask = torch.zeros(T3.SLOTS,device=T3.DEV,dtype=torch.bool)
        mask[self.world_cells] = True
        block = (run['valid'] & ~tag.native_supported)[...,None] & mask
        if tag.rows:
            block[tag.lane,tag.time,tag.dst] = False
        run['unsupported'], run['complete_route'] = block,tag

    def layer(self,i,h,run):
        lead = self.writer(i)
        if i!=lead:
            assert lead<i
            run['bank'][i] = run['bank'][lead]
            return run['store_reads'][lead]
        if i==0:
            run['store_reads'] = {}
            if run['mode']=='clean':
                S.D.AlignedWrites.prepare_route(self,run)
                run['unsupported'] = S.mask_read(self,run,self.model().t3_eval['ts'],self.written,
                                                 self.world_cells,run['complete_route'])
        p = run['complete_route']
        run['capture_read_factors'] = bool(p.rows)
        native = super().layer(i,h,run)
        bank = run['bank'][i]
        if 'frame_scale' in run:
            bank['unscaled_wts'] = bank['wts']/run['extended_scale']
        result = native.unflatten(-1,(T3.SLOTS,self.c))
        if p.rows:
            with torch.autocast('cuda',enabled=False):
                recalled = C.grouped_reads(self,i,bank['read_factors'],p)
            result = result.clone()
            result[p.lane,p.time,p.dst] = recalled
        empty = (bank['q'] @ self.banks[i].W2_0.T).unflatten(-1,(T3.SLOTS,self.c))
        output = torch.where(run['unsupported'][...,None],empty,result).flatten(-2)
        run['store_reads'][i] = output
        return output

    def next_state(self,run):
        z = super().next_state({**run,'bank':[run['bank'][i] for i in self.writers]})
        scale = run.get('frame_scale',torch.ones_like(run['valid'],dtype=torch.float32))
        z['pend_scale'] = scale[:,run['js']-self.window:]
        run.pop('store_reads')
        return z

    def comparison_reads(self,run,fix):
        reads = [x[len(fix)] for x in run['reads']]
        empty = []
        for i,b in enumerate(run['bank']):
            w = self.banks[self.writer(i)].W2_0
            q = (b['q']@w.T)*run['valid'][...,None]
            empty.append(self.tokens(q.unflatten(-1,(T3.SLOTS,self.c)),fix))
        return {'memory':reads,'empty':empty}


def install(stores, precision='fp64', track=False, context=False):
    return lambda model,cfg:T3.install(model,cfg,memory_factory=lambda den,c:
                                       Grouped(den,c,stores,precision,track,context))


def train(stores,steps,updates,precision,tag):
    timing = updates!=3000
    T3.OUT = HERE/'run'/tag
    provider = SupportedShards(shard=3 if timing else 64,output=T3.OUT/'route_shards.json')
    stages = defaultdict(list)
    record = {}
    warm_solver_checks = []

    def setup(model,cfg):
        mem = install(stores,precision,track=timing)(model,cfg)
        record['mem'] = mem
        assert len(mem.banks)==8 and len(mem.writers)==stores
        assert all(bool((b.gate==0).all()) for b in mem.banks)
        return mem

    @contextmanager
    def phase(name):
        a,b = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        a.record()
        try:
            yield
        finally:
            b.record()
            stages[name].append((a,b))

    def validate(u):
        if u in (2,updates):
            mem = record['mem']
            stat = {name:None if p.grad is None else float(p.grad.norm()) for name,p in mem.named_parameters()}
            assert all(g is not None and np.isfinite(g) and g>0 for g in stat.values()),stat
            warm_solver_checks.append({'update':u,'parameter_gradients':len(stat),'read_sites':8})

    saves = [updates] if tag=='g4-64-value32' else ([] if timing else CHECKPOINTS)
    wall = T3.train(updates=updates,steps=steps,saves=saves,
                    install_fn=setup,route_provider=provider,label='train',
                    **({'profile_section':phase,'profile_update':validate} if timing else {}))
    mem = record['mem']
    expected = updates*stores*(2 if steps==64 else 8)
    assert mem.solve_calls==expected,(mem.solve_calls,expected)
    clock = dict(stores=stores,steps=steps,updates=updates,precision=precision,
                 warm_mean=float(np.mean(wall[1:])),peak_gib=torch.cuda.max_memory_allocated()/2**30,
                 state_bytes=mem.last_carry_bytes,solves=mem.solve_calls,cold_gates=8,
                 compiled_seconds=sum(x['seconds'] for x in provider.blocks),gradient_checks=warm_solver_checks)
    if timing:
        stages['bank_layer_forward'] = O.P.LAYERS
        clock['phases'] = {k:sum(a.elapsed_time(b) for a,b in v[len(v)//updates:])/(1000*(updates-1))
                           for k,v in stages.items()}
    M.atomic_json(T3.OUT/'timing.json',clock)
    print(json.dumps(clock),flush=True)


def arm(stores):
    """Run and evaluation folders of a trained store count (four: the original arm's names)."""
    return ('main','eval') if stores==4 else (f'main{stores}',f'eval{stores}')


def evaluate(update,writer='clean',smoke=False,stores=4):
    T3.OUT = HERE/'run'/(('smoke_eval' if stores==4 else f'smoke_eval{stores}') if smoke else arm(stores)[1])
    if writer=='noisy':
        saved = torch.load(T3.ROOT/T3.CFG['start'],map_location='cpu',mmap=True,weights_only=False)
        T3.context_pass = S.D.N.NoisyContext('ramp',saved)
    if smoke:
        T3.CFG['eval']['chunks'] = T3.CFG['eval']['warm']+1
    path = HERE/'run'/('g4-64-value32' if smoke else arm(stores)[0])/f'model_{update}.pt'
    if smoke and stores!=4:   # no saved pilot weights at this store count: P1.5 with the memory at zero gates
        path = 'start'
    T3.evaluate(path,f'{writer}_{update}',install_fn=install(stores,context=True),controls=('memory','empty'))


def evaluate_reference(update):
    T3.OUT = HERE/'run/eval'
    path = M.HERE/'run'/f'model_{update}.pt'
    maker = lambda model,cfg:T3.install(model,cfg,memory_factory=S.Clean)
    T3.evaluate(path,f'eight_{update}',install_fn=maker,controls=('memory','empty'))


def pilot_report():
    runs = {(n,s,p):json.loads((HERE/'run'/f'g{n}-{s}-{p}/timing.json').read_text())
            for n in (8,4,2) for s in (64,256) for p in ('fp64','value32') if p=='fp64' or n==4}
    groups = {n:{s:runs[n,s,'fp64']['warm_mean'] for s in (64,256)} for n in (8,4,2)}
    cold = []
    skip = {'update','memory_lr','grad_norm_memory','grad_norm_backbone','grad_norm','sec_per_update','sec_last',
            'peak_gib','memory_grads','gate_norm','write_weight_mean_std_p05_p50_p95','sigma'}
    for s in (64,256):
        rows = {n:json.loads((HERE/'run'/f'g{n}-{s}-fp64/train_log.json').read_text())[0] for n in (8,4,2)}
        for n in (4,2):
            delta = max(abs(rows[n][k]-rows[8][k])/max(abs(rows[8][k]),1e-6) for k in rows[8].keys()-skip)
            assert delta<.005,(n,s,delta)
            cold.append((n,s,delta))
    out = dict(seconds=groups,shared_cold_first_loss_max_relative=cold,
               fp32_value_seconds={s:runs[4,s,'value32']['warm_mean'] for s in (64,256)},
               carry_mib={n:runs[n,64,'fp64']['state_bytes']/2**20 for n in (8,4,2)})
    M.atomic_json(HERE/'pilot.json',out)
    print(json.dumps(out),flush=True)


if __name__=='__main__':
    if ARGS[0]=='train':
        train(*map(int,ARGS[1:4]),*ARGS[4:])
    elif ARGS[0]=='eval':   # eval <update> <writer> [stores]
        evaluate(int(ARGS[1]),ARGS[2],stores=int(ARGS[3]) if len(ARGS)>3 else 4)
    elif ARGS[0]=='reference':
        evaluate_reference(int(ARGS[1]))
    elif ARGS[0]=='eval-smoke':   # eval-smoke <writer> [stores]
        evaluate(6,ARGS[1],smoke=True,stores=int(ARGS[2]) if len(ARGS)>2 else 4)
    elif ARGS==['pilot']:
        pilot_report()
