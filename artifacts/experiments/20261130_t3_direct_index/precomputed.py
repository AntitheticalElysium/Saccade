"""Compile the exact staged route into episode-indexed sparse row tables."""

from collections import defaultdict
import json
import time
from types import SimpleNamespace

import numpy as np
from scipy.sparse import csr_array
import torch

from .replay import C, HERE, Packet, T3


class Plans:
    def __init__(self, slots, device, window):
        self.slots, self.device = slots, device
        self.window = window
        self.pairs = defaultdict(dict)
        self.keys = defaultdict(dict)

    def add(self, run, packet, start=None):
        if not packet.rows:
            return
        indices = {}
        for b,t,phase,source,target in packet.rows:
            ident, timestamp = run['phase_occurrence'][b,t]
            if ident not in indices:
                order = {}
                for k,p in enumerate(run['phase_history'][ident].cpu().numpy()):
                    order.setdefault(p.tobytes(),k)
                indices[ident] = order
            ep = int(run['ep'][b,t])
            base = 0 if start is None else start[ident]
            timestamp += base
            assert timestamp == run['ts'][b,t]
            donor = indices[ident][phase] + base
            assert donor < timestamp - self.window
            old = self.pairs[ep].setdefault((timestamp,target), (donor,source))
            assert old == (donor,source)
            assert self.keys[ep].setdefault(donor,phase) == phase

    def freeze(self, build_dense=True):
        self.data = {}
        self.dense = {}
        self.bytes = 0
        self.dense_bytes = 0
        for e, p in self.pairs.items():
            t, dst = np.array(list(p)).T
            donor, src = np.array(list(p.values())).T
            packed = (donor * len(self.slots) + src + 1).astype(np.int32)
            a = csr_array((packed,(t,dst)),shape=(int(t.max())+1,len(self.slots)))
            keys = np.stack([np.frombuffer(phase,dtype=np.float32) for phase in self.keys[e].values()])
            offsets = np.full(a.shape[0], -1, dtype=np.int32)
            offsets[list(self.keys[e])] = np.arange(len(keys), dtype=np.int32)
            self.data[e] = (a, offsets, keys)
            self.bytes += a.data.nbytes + a.indices.nbytes + a.indptr.nbytes + keys.nbytes + offsets.nbytes
            if build_dense:
                self.dense[e] = (a.toarray(), offsets, keys)
                self.dense_bytes += self.dense[e][0].nbytes + offsets.nbytes + keys.nbytes
        self.pairs.clear()
        self.keys.clear()

    def lookup(self, ep, ts, valid, dense=False):
        indices, phases = [], []
        layout = self.dense if dense else self.data
        for e in np.unique(ep[valid]):
            if e not in layout:
                continue
            mat, offsets, keys = layout[e]
            b,t = np.nonzero(valid & (ep == e) & (ts < mat.shape[0]))
            a = mat[ts[b,t]]
            if dense:
                row,dst = np.nonzero(a)
                payload = a[row,dst]
            else:
                row = np.repeat(np.arange(len(b)),np.diff(a.indptr))
                dst,payload = a.indices,a.data
            if row.size:
                donors, src = np.divmod(payload-1,len(self.slots))
                indices.append(np.stack((b[row],t[row],donors,src,dst)))
                phases.append(keys[offsets[donors]])
        return Packet(indices, phases, self.slots, self.device)


@torch.no_grad()
def benchmark():
    probe = C.Compare('staged')
    parts = T3.PL.load()
    mem = SimpleNamespace(code=parts['code'].W, window=T3.CFG['memory']['window'])
    ckpt = torch.load(T3.ROOT / T3.CFG['start'], map_location='cpu', mmap=True, weights_only=False)
    cfg = ckpt['cfg']
    del ckpt
    eval_cfg = T3.CFG['eval']
    mode = eval_cfg['seed']
    dev = [e for e in T3.D.load_split(cfg)['dev'] if e.T >= 256]
    data = [dev[i] for i in np.random.default_rng(mode).choice(len(dev),eval_cfg['episodes'],replace=False)]
    stream = T3.PR.PosStreams(data,cfg['data']['streams'],T3.CTX_P,seed=mode,targets_offsets=T3.D.frame_offsets(data))
    labels, origins = T3.AU.parts_from_dev(data)
    lanes = np.array_split(np.arange(cfg['data']['streams']), cfg['data']['accumulate_at_64'])
    plans = Plans(np.arange(T3.M.N),probe.offsets.device,mem.window)
    workload, original = [], []
    compile_seconds, pack_seconds = 0., 0.
    for u in range(eval_cfg['chunks']):
        sample = stream.next(64)
        poses = T3.positions(sample, labels, origins)
        for r in lanes:
            valid = sample['valid'][r]
            run = dict(pos=poses[r], uid=torch.as_tensor(sample['episode'][r],device=T3.DEV),
                       valid=torch.as_tensor(valid,device=T3.DEV), ep=sample['ep_index'][r],ts=sample['ts'][r])
            torch.cuda.synchronize()
            tick = time.perf_counter()
            probe.observe(mem,run)
            if u < eval_cfg['warm']:
                continue
            packet = C.cached_route(mem,run,list(run['phase_occurrence']),probe.world_cells,
                                    probe.null,probe.local_reach,probe.all_cache)
            torch.cuda.synchronize()
            compile_seconds += time.perf_counter()-tick
            tick = time.perf_counter()
            plans.add(run,packet)
            pack_seconds += time.perf_counter()-tick
            original.append(packet.rows)
            valid = valid.copy()
            valid[:,:T3.CTX_P] = False
            workload.append((run['ep'],run['ts'],valid))
    t0 = time.perf_counter()
    plans.freeze()
    pack_seconds += time.perf_counter()-t0
    frames = sum(int(a[-1].sum()) for a in workload)
    timings = {}
    for dense in (False,True):
        for ref, request in zip(original,workload):
            p = plans.lookup(*request,dense=dense)
            got = []
            if p.rows:
                b,t,_,src,dst = p.coords
                phase = p.phases[p.group].cpu().numpy()
                got = [(x,y,k.tobytes(),a,z) for x,y,k,a,z in zip(b,t,phase,src,dst)]
            assert len(got) == len(ref) and set(got) == set(ref)
        trials = []
        for _ in range(5):
            torch.cuda.synchronize()
            start = time.perf_counter()
            for request in workload:
                plans.lookup(*request,dense=dense)
            torch.cuda.synchronize()
            trials.append(1000*(time.perf_counter()-start)/frames)
        timings['dense' if dense else 'csr'] = dict(gather_ms=float(np.median(trials)),trials=trials,
                                                       resident_bytes=plans.dense_bytes if dense else plans.bytes)
    out = dict(frames=frames,routes=sum(map(len,original)),identical=True,
               compile_ms_per_frame=1000*(compile_seconds+pack_seconds)/frames,
               live_score_ms_per_frame=1000*compile_seconds/frames, layouts=timings)
    (HERE/'precomputed.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out),flush=True)


if __name__ == '__main__':
    benchmark()
