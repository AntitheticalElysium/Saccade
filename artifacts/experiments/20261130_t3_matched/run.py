"""Bound the exact route compiler and run the original-length comparison."""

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
I = importlib.import_module('artifacts.experiments.20261130_t3_integrated.run')
T3, C, R = I.T3, I.C, I.R
HERE = Path(__file__).resolve().parent
STEPS = 64
CHECKPOINTS = (500,1000,2000,3000)


def atomic_json(path, data):
    temp = path.with_suffix('.json.tmp')
    temp.write_text(json.dumps(data,indent=2)+'\n')
    temp.replace(path)


class Shards(I.RouteProvider):
    def __init__(self, shard=64, output=None):
        super().__init__()
        self.shard = shard
        self.output = output
        self.blocks = []

    def prepare(self, mem, stream, steps, updates, batches, spos, start):
        self.mem, self.stream = mem, stream
        self.steps, self.updates, self.batches = steps, updates, batches
        self.spos, self.offsets = spos, start
        self.start(mem)
        self.compile(1)

    def before_update(self, u):
        if u == self.stop:
            self.compile(u)

    def prefix(self, previous, chunk):
        """Include routes for the saved overlap, with their original donor phases."""
        copied = 0
        for lane, t in zip(*np.nonzero(chunk['valid'][:,:T3.CTX_P])):
            uid, sweep = int(chunk['episode'][lane,t]), int(chunk['ts'][lane,t])
            if uid not in previous.data:
                continue
            mat, index, phases = previous.data[uid]
            if sweep>=mat.shape[0]:
                continue
            lo,hi = mat.indptr[sweep:sweep+2]
            for target, packed in zip(mat.indices[lo:hi],mat.data[lo:hi]):
                donor, src = divmod(int(packed)-1,len(self.plans.slots))
                assert 0<=index[donor] and donor<sweep-self.mem.window
                self.plans.pairs[uid][(sweep,int(target))] = (donor,src)
                self.plans.keys[uid][donor] = phases[index[donor]].tobytes()
                copied += 1
        return copied

    @torch.no_grad()
    def compile(self, u):
        begin = time.perf_counter()
        state = copy.deepcopy(self.stream.state())
        previous = self.plans
        self.plans = R.Plans(previous.slots,previous.device,self.mem.window)
        self.stop = min(self.updates+1,u+self.shard)
        self.schedule = []
        count = 0
        prefix_rows = 0
        try:
            for idx in range(u,self.stop):
                chunk = self.stream.next(self.steps)
                if idx==u and self.blocks:
                    prefix_rows = self.prefix(previous,chunk)
                pos = T3.positions(chunk,self.spos,self.offsets)
                for rows in self.batches:
                    self.schedule.append(I.chunk_id(chunk,rows))
                    count += self.add(self.mem,pos[rows],chunk['episode'][rows],chunk['ts'][rows],chunk['valid'][rows])
        finally:
            self.stream.load_state(state)
        self.plans.freeze(build_dense=False)
        self.iterator = iter(self.schedule)
        record = dict(first=u,last=self.stop-1,routes=count,prefix_routes=prefix_rows,
                      packed_bytes=self.plans.bytes,seconds=time.perf_counter()-begin)
        self.blocks.append(record)
        if self.output is not None:
            atomic_json(self.output,self.blocks)
        print('compiled shard',json.dumps(record),flush=True)


class MatchedBank(I.Integrated):
    measure_layers = False


def install(model, cfg):
    bank = T3.install(model,cfg,memory_factory=MatchedBank)
    assert len(bank.banks)==8 and all(bool((b.gate==0).all()) for b in bank.banks)
    return bank


def train(task):
    smoke = task in ('smoke','empty')
    T3.OUT = HERE/'run'/task if smoke else HERE/'run'
    T3.OUT.mkdir(parents=True,exist_ok=True)
    provider = Shards(shard=2 if smoke else 64,output=T3.OUT/'route_shards.json')
    updates = 4 if smoke else CHECKPOINTS[-1]
    if not smoke:
        assert not list(T3.OUT.glob('model_*.pt')), 'matched output directory already contains checkpoints'
    seed_path = T3.ROOT/T3.CFG['start']
    print('P1.5 parent',str(seed_path),'schedule',updates,'updates, eight FP64 banks',flush=True)
    clock = T3.train(updates=updates,steps=STEPS,smoke=smoke,saves=[] if smoke else CHECKPOINTS,
                     install_fn=install,label='train',memory_on=task!='empty',route_provider=provider)
    elapsed = sum(b['seconds'] for b in provider.blocks)
    atomic_json(T3.OUT/'timing.json',dict(updates=len(clock),warm_mean=float(np.mean(clock[1:])),
                                         peak_gib=torch.cuda.max_memory_allocated()/2**30,compile_seconds=elapsed))


def preflight():
    with (HERE/'run/empty/train_log.json').open() as f:
        off = json.load(f)
    with (HERE/'run/smoke/train_log.json').open() as f:
        on = json.load(f)
    ignore = {'memory_lr','memory_grads','gate_norm','write_weight_mean_std_p05_p50_p95','sec_last','sec_per_update',
              'peak_gib','grad_norm_memory','grad_norm','grad_norm_backbone','update','sigma'}
    relative = {k:abs(off[0][k]-on[0][k])/max(abs(off[0][k]),1e-6) for k in off[0].keys()-ignore}
    assert max(relative.values()) < .005, relative
    assert set(on[1]['memory_grads'])==set(on[3]['memory_grads']) and len(on[3]['memory_grads'])==96
    assert all(np.isfinite(g) and g>0 for g in on[3]['memory_grads'].values())
    plan = json.loads((HERE/'run/smoke/route_shards.json').read_text())
    assert len(plan)==2 and plan[1]['prefix_routes']>0
    atomic_json(HERE/'run/preflight.json',dict(terms=len(relative),first_scored_term_relative_error=max(relative.values()),
                component_errors=relative,nonzero_finite_bank_gradients=len(on[3]['memory_grads']),
                prefix_routes_in_second_shard=plan[1]['prefix_routes'],passed=True))


@torch.no_grad()
def parity():
    saved = torch.load(T3.ROOT/T3.CFG['start'],map_location='cpu',weights_only=False,mmap=True)
    cfg = saved['cfg']
    data = cfg['data']
    episodes = T3.D.load_split(cfg)['train']
    stream = T3.PR.PosStreams(episodes,data['streams'],data['context_prefix'],seed=saved['world_seed'],
                              targets_offsets=T3.D.frame_offsets(episodes))
    stream.load_state(saved['streams'])
    snapshots = copy.deepcopy(stream.state())
    spos, start = T3.PR.label_positions(episodes)
    rows = np.array_split(np.arange(data['streams']),data['accumulate_at_64'])
    from types import SimpleNamespace
    mem = SimpleNamespace(code=T3.PL.load()['code'].W.detach(),window=T3.CFG['memory']['window'])
    full, sharded = I.RouteProvider(), Shards(shard=2)
    lengths = 8
    for mapper in (full,sharded):
        mapper.prepare(mem,stream,STEPS,lengths,rows,spos,start)
        assert repr(stream.state()) == repr(snapshots)
    n, boundary = 0, 0
    for u in range(1,lengths+1):
        sharded.before_update(u)
        chunk = stream.next(STEPS)
        for lanes in rows:
            a,b = full.lookup(chunk,lanes),sharded.lookup(chunk,lanes)
            assert bool(a.rows)==bool(b.rows)
            if not a.rows:
                continue
            for x,y in zip(a.coords,b.coords):
                np.testing.assert_array_equal(x,y)
            for field in ('phases','lane','time','src','dst','group','group_time'):
                assert torch.equal(getattr(a,field),getattr(b,field)), (u,field)
            n += len(a.coords[0])
            if (u-1)%sharded.shard == 0 and u>1:
                boundary += int((a.coords[1] < T3.CTX_P).sum())
    assert boundary>0
    report = {'updates':lengths,'routes_compared':n,'boundary_prefix_routes':boundary,'bit_equal':True}
    atomic_json(HERE/'run/route_parity.json',report)
    print(json.dumps(report),flush=True)


def evaluate(update, writer='clean'):
    path = HERE/'run'/f'model_{update}.pt'
    state = torch.load(path,weights_only=True,map_location='cpu',mmap=True)
    assert state['update']==update
    del state
    T3.OUT = HERE/'run/eval'
    factory = T3.install
    if writer=='noisy':
        replay = importlib.import_module('artifacts.experiments.20261130_t3_writer_noise.replay')
        saved = torch.load(T3.ROOT/T3.CFG['start'],map_location='cpu',mmap=True,weights_only=False)
        T3.context_pass = replay.NoisyContext('ramp',saved)
        factory = replay.install
    T3.evaluate(path,f'{writer}_{update}',read_probe=I.ReadParity(compare_live=False),install_fn=factory,
                controls=('memory','empty'))


def dream():
    D = importlib.import_module('artifacts.experiments.20261130_t3_integrated.dream')
    data = D.evaluate(HERE/'run/model_3000.pt','matched_3000')
    np.savez(HERE/'run/eval/dream_3000.npz',**data)


def compare():
    out = HERE/'run/eval'
    root = HERE.parent
    reference = {'T3':root/'20261128_t3_finetune/run',
                 'HaSH':root/'20261128_hash_finetune/run',
                 'hybrid':root/'20261129_hybrid_finetune/run'}
    report = {}
    for u in CHECKPOINTS:
        with np.load(out/f'eval_clean_{u}.npz') as rows:
            ep = rows['ep']
            draws = np.random.default_rng(301130).integers(1<<30,size=(6000,len(np.unique(ep))))
            groups = ('full','archived','archived_exact_pose','archived_unseen_pose','new','s0_full','s0_archived')
            result = {'aligned_vs_empty':{g:T3.paired(rows['compiled/'+g],rows['empty/'+g],ep,draws) for g in groups}}
            peers = {name:(p/f'eval_update_{u}.npz','memory') for name,p in reference.items()}
            if u==3000:
                peers['aligned_T3'] = (C.HERE/'run/eval_aligned_staged.npz','cached_align')
            for tag,(path,arm) in peers.items():
                if not path.is_file():
                    continue
                with np.load(path) as old:
                    for k in ('ep','ts','count_archived','count_archived_exact_pose','count_archived_unseen_pose','count_new'):
                        np.testing.assert_array_equal(old[k],rows[k])
                    result['vs_'+tag] = {g:T3.paired(rows['compiled/'+g],old[arm+'/'+g],ep,draws) for g in groups}
            report[str(u)] = result
    atomic_json(out/'comparison.json',report)
    with np.load(out/'dream_3000.npz') as new, np.load(I.HERE/'dream_rows.npz') as old:
        np.testing.assert_array_equal(new['ep'],old['original/ep'])
        np.testing.assert_array_equal(new['step'],old['original/step'])
        ep = new['ep']
        draws = np.random.default_rng(142833).integers(1<<30,size=(6000,len(np.unique(ep))))
        groups = ('full','archived','exact','shifted','new')
        atomic_json(out/'dream_comparison.json',{
            'vs_empty':{g:T3.paired(new['compiled/'+g],new['empty/'+g],ep,draws) for g in groups},
            'vs_original_T3':{g:T3.paired(new['compiled/'+g],old['original/compiled/'+g],ep,draws) for g in groups},
        })


if __name__=='__main__':
    if ARGS[0] in ('train','empty','smoke'):
        train(ARGS[0])
    elif ARGS==['parity']:
        parity()
    elif ARGS==['preflight']:
        preflight()
    elif ARGS[0]=='eval':
        evaluate(int(ARGS[1]),*ARGS[2:])
    elif ARGS==['dream']:
        dream()
    elif ARGS==['compare']:
        compare()
