"""Use an addressed array for learned location buckets on a bounded map."""

from collections import defaultdict
import importlib
import json
from pathlib import Path
import sys

import numpy as np
import torch


ARGS = sys.argv[1:]
if __name__ == '__main__':
    sys.argv = sys.argv[:1]
C = importlib.import_module('artifacts.experiments.20261129_t3_aligned_cost.replay')
T3 = C.T3
HERE = Path(__file__).resolve().parent
MISSING = np.iinfo(np.int32).max


class Raster:
    def __init__(self, offset, reach, order):
        self.offset = offset
        self.reach = reach
        self.order = order
        self.pose = np.empty((0, 2), dtype=np.int32)
        self.table = None
        self.slots = None
        self.lo = None

    def append(self, pose):
        index = len(self.pose)
        world = pose[:, None] + self.offset
        lo, hi = world.min(axis=(0, 1)), world.max(axis=(0, 1)) + 1
        if self.table is None:
            table = np.full(tuple(hi-lo), MISSING, dtype=np.int32)
            slots = np.full((*table.shape,len(self.offset)),MISSING,dtype=np.int32) if self.order is not None else None
        else:
            old_hi = self.lo + self.table.shape
            lo, hi = np.minimum(lo, self.lo), np.maximum(hi, old_hi)
            if np.array_equal(hi-lo, self.table.shape):
                table = self.table
                slots = self.slots
            else:
                table = np.full(tuple(hi-lo), MISSING, dtype=np.int32)
                a, b = self.lo-lo, old_hi-lo
                table[a[0]:b[0], a[1]:b[1]] = self.table
                slots = None
                if self.slots is not None:
                    slots = np.full((*table.shape,len(self.offset)),MISSING,dtype=np.int32)
                    slots[a[0]:b[0], a[1]:b[1]] = self.slots
        addresses = world - lo
        source = np.arange(index * len(self.offset), (index + len(pose)) * len(self.offset), dtype=np.int32)
        np.minimum.at(table, (addresses[..., 0].ravel(), addresses[..., 1].ravel()), source)
        if slots is not None:
            n = len(self.offset)
            seq = np.arange(index, index + len(pose), dtype=np.int32)
            np.minimum.at(slots, (addresses[...,0],addresses[...,1],np.arange(n)[None]), seq[:,None])
            old = self.pose[-self.reach:,None] + self.offset - lo
            all_addr = np.concatenate([old,addresses],axis=0)
            linear = (all_addr[...,0]*table.shape[1] + all_addr[...,1]).ravel()
            sorted_ids = np.argsort(linear,kind='stable')
            a,b = sorted_ids[1:],sorted_ids[:-1]
            seen = np.zeros_like(linear,dtype=np.bool_)
            seen[a] = (linear[a] == linear[b]) & ((a//n - b//n) <= self.reach)
            self.recent = seen.reshape(-1,n)[len(old):]
            self.start = index
        self.slots = slots
        self.table, self.lo = table, lo
        self.pose = np.concatenate((self.pose, pose), axis=0)

    def get(self, t, window, footprint, foot_lo, reach):
        world = self.pose[t, None] + self.offset
        ij = world - self.lo
        first = self.table[ij[..., 0], ij[..., 1]]
        donor, slot = np.divmod(first, len(self.offset))
        # The table can contain new frames of this chunk. Their timestamps
        # prevent them from being used until the actual bank can read them.
        eligible = donor < t[:, None] - window
        if self.slots is not None:
            it, dst = np.nonzero(eligible & ~self.recent[t-self.start])
            addr = ij[it,dst]
            order = self.order[dst]
            options = self.slots[addr[:,0,None],addr[:,1,None],order]
            which = (options < t[it,None] - window).argmax(-1)
            row = np.arange(len(it))
            return it,dst,options[row,which],order[row,which]
        latest = t[:, None] - np.arange(1, reach+1)
        recent = world[:, None] - self.pose[np.maximum(0, latest), None] - foot_lo
        upper = np.asarray(footprint.shape) - 1
        inside = ((recent >= 0) & (recent <= upper)).all(-1)
        recent = np.clip(recent, 0, upper)
        shown = inside & (latest[..., None] >= 0) & footprint[recent[..., 0], recent[..., 1]]
        it, dst = np.nonzero(eligible & ~shown.any(1))
        return it, dst, donor[it, dst], slot[it, dst]


class Packet:
    """Group the addresses of selected rows without per-cell Python work."""
    def __init__(self, batches, phases, slots, device):
        self.rows = bool(batches)
        if not batches:
            return
        lane, time, donor, src, dst = np.concatenate(batches, 1)
        order = np.stack((lane, time, donor), -1)
        keys, first, group = np.unique(order, axis=0, return_index=True, return_inverse=True)
        self.group_lane = keys[:, 0]
        self.lane, self.time, self.src, self.dst, self.group, self.group_time = (
            torch.as_tensor(value.astype(np.int64), device=device)
            for value in (lane, time, slots[src], slots[dst], group, keys[:, 1]))
        self.phases = torch.as_tensor(np.concatenate(phases, 0)[first], device=device)
        self.coords = lane, time, donor, slots[src], slots[dst]


class Probe(C.Compare):
    modes = ('direct', 'staged')

    def __init__(self, ranked=False):
        super().__init__('staged')
        self.modes = ('ranked',) if ranked else type(self).modes
        self.index = {}
        parts = T3.PL.load()
        self.decoder = parts['code'].wp().detach().cpu().numpy()
        self.resolution = T3.PL.CFG['sensor']['motion_resolution']
        self.offset = self.quantize(self.offsets.detach().cpu().numpy())
        self.order = None
        if ranked:
            delta = self.resolution * (self.offset[:,None,:] - self.offset[None,:,:])
            psi = self.offsets.detach().cpu().numpy()
            step = delta @ parts['code'].W.detach().cpu().numpy().T
            similarity = np.cos(step + psi[None] - psi[:,None]).mean(-1)
            self.order = np.argsort(-similarity,axis=-1,kind='stable')
        assert len(np.unique(self.offset, axis=0)) == len(self.offset)
        self.foot_lo = self.offset.min(0)
        ij = self.offset - self.foot_lo
        self.foot = np.zeros(tuple(ij.max(0)+1), dtype=np.bool_)
        self.foot[tuple(ij.T)] = True
        self.match = np.zeros(3, dtype=np.int64)
        self.max_table = 0

    def quantize(self, phase):
        return np.rint((phase @ self.decoder.T) / self.resolution).astype(np.int32)

    def observe(self, mem, run):
        super().observe(mem, run)
        self.time_('build', len(run['phase_occurrence']), self.update_index, run)

    def update_index(self, run):
        all_poses = run['phase_history']
        new = {key: self.index[key] if key in self.index else Raster(self.offset,self.local_reach,self.order)
               for key in all_poses}
        run['new_phases'] = {}
        for key, pose in new.items():
            phases = all_poses[key].cpu().numpy()
            run['new_phases'][key] = phases
            pose.append(self.quantize(phases[len(pose.pose):]))
            self.max_table = max(self.max_table, pose.table.size)
        self.index = {key: self.index[key] for key in self.history if key in self.index}
        self.index.update(new)

    def select(self, mem, run, choices):
        requests = defaultdict(list)
        for b, t in choices:
            id_, pos = run['phase_occurrence'][b, t]
            requests[id_].append((b, t, pos))
        batches, phases = [], []
        for ident, query in requests.items():
            lane, time, t = np.asarray(query).T
            it, dst, donor, src = self.index[ident].get(t, mem.window, self.foot, self.foot_lo, self.local_reach)
            if it.size:
                batches.append(np.stack((lane[it], time[it], donor, src, dst)))
                phases.append(run['new_phases'][ident][donor])
        return Packet(batches, phases, self.world_cells, self.offsets.device)

    @torch.autocast('cuda', enabled=False)
    def __call__(self, mem, run, _archive, labels, choices):
        packets = {}
        result = {}
        all_frames = list(run['phase_occurrence'])
        staged = lambda c, cache: C.cached_route(mem, run, c, self.world_cells,
                                                 self.null, self.local_reach, cache)
        for key in self.modes:
            route = staged if key == 'staged' else lambda c, _: self.select(mem,run,c)
            packet = route(choices, self.cache)
            result[key] = C.make_reads(mem, run, packet, C.grouped_reads)
            packets[key] = packet
            frame = self.time_(key+'_route', len(all_frames), route, all_frames, self.all_cache)
            self.time_(key+'_read', len(all_frames), C.make_reads, mem, run, frame, C.grouped_reads)
        direct = packets[self.modes[0]]
        if direct.rows:
            b, t, donor, src, dst = direct.coords
            for e in np.unique(run['ep'][b, t]):
                m = run['ep'][b,t] == e
                lab = labels[e]
                time, past, a, z = run['ts'][b[m], t[m]], donor[m], src[m], dst[m]
                archived = lab['kind'][time,z] == 2
                offsets = C.A.A.OFFSETS
                correct = ((lab['pos'][time] + offsets[z]) == (lab['pos'][past] + offsets[a])).all(-1)
                assert (past < time - mem.window).all()
                self.match += np.array([m.sum(), archived.sum(), (archived & correct).sum()])
        return result


def main():
    weights = T3.OUT / 'model_3000.pt'
    T3.OUT = HERE / 'run'
    ranked = ARGS == ['ranked']
    label = 'ranked' if ranked else 'direct'
    probe = Probe(ranked)
    T3.evaluate(weights, label, read_probe=probe)
    with np.load(T3.OUT/f'eval_{label}.npz') as a, np.load(T3.OUT/'eval_direct.npz') as prior:
        for k in ('ep','ts','count_archived','count_archived_exact_pose','count_archived_unseen_pose','count_new'):
            np.testing.assert_array_equal(prior[k],a[k])
        ep = a['ep']
        draws = np.random.default_rng(301130).integers(1 << 30, size=(6000,len(np.unique(ep))))
        groups = ('full', 'archived', 'archived_exact_pose', 'archived_unseen_pose', 's0_archived_unseen_pose', 'new')
        comparisons = [(label,'staged'),('staged','memory')]
        if ranked:
            comparisons.append(('ranked','direct'))
        paired = {key if ref != 'direct' else 'ranked_vs_first': {g:T3.paired(
                    (a if key == label else prior)[f'{key}/{g}'],prior[f'{ref}/{g}'],ep,draws) for g in groups}
                  for key,ref in comparisons}
    ms = {}
    for stage in sorted({t['stage'] for t in probe.time}):
        subset = [t for t in probe.time if t['stage'] == stage]
        ms[stage] = 1000*sum(t['seconds'] for t in subset)/sum(t['requests'] for t in subset)
    report = {'paired': paired, 'ms_per_stream_frame': ms, 'match': probe.match.tolist(),
              'max_table_cells': probe.max_table, 'offsets': probe.offset.tolist()}
    (HERE/('ranked.json' if ranked else 'results.json')).write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
