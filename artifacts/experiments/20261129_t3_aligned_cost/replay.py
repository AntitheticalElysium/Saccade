"""Compare the aligned T3 reader before and after memoizing its learned correspondence."""

from collections import OrderedDict
import importlib
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch


A = importlib.import_module('artifacts.experiments.20261129_t3_associative_read.probe')
T3 = A.T3
HERE = Path(__file__).resolve().parent


class PairScores:
    """A bounded cache of scores. Eviction causes recomputation, never support loss."""

    def __init__(self, offsets, capacity=65_536):
        self.offsets = offsets
        self.capacity = capacity
        self.cache = OrderedDict()
        self.hits, self.misses = 0, 0

    def fetch(self, pairs):
        result, missing = {}, []
        for k in dict.fromkeys(pairs):
            if k in self.cache:
                result[k] = self.cache[k]
                self.cache.move_to_end(k)
                self.hits += 1
            else:
                missing.append(k)
        self.misses += len(missing)
        for lo in range(0, len(missing), 384):
            block = missing[lo:lo + 384]
            source = dict.fromkeys(key for pair in block for key in pair)
            index = {p: i for i, p in enumerate(source)}
            poses = torch.as_tensor(np.stack([np.frombuffer(p, dtype=np.float32) for p in source]),
                                    device=self.offsets.device)
            emb = A.cell_keys(poses, self.offsets)
            q, d = zip(*[(index[a], index[b]) for a, b in block])
            scores, slots = (emb[list(q)] @ emb[list(d)].mT / poses.shape[1]).max(-1)
            scores, slots = scores.cpu().numpy(), slots.to(torch.uint8).cpu().numpy()
            for i, k in enumerate(block):
                row = scores[i].copy(), slots[i].copy()
                result[k] = self.cache[k] = row
            while len(self.cache) > self.capacity:
                self.cache.popitem(last=False)
        return result


class PoolScores:
    """Cache the original matrix calculation, including its pool width and order."""

    def __init__(self, offsets, capacity=8192):
        self.offsets = offsets
        self.capacity = capacity
        self.cache = OrderedDict()
        self.hits, self.misses = 0, 0

    def score(self, phase, donors):
        key = phase, donors
        if key in self.cache:
            self.hits += 1
            self.cache.move_to_end(key)
            return self.cache[key]
        self.misses += 1
        q = torch.as_tensor(np.frombuffer(phase, np.float32).copy(), device=self.offsets.device)
        d = torch.as_tensor(np.stack([np.frombuffer(x, np.float32) for x in donors]), device=q.device)
        emb = A.cell_keys(d, self.offsets).flatten(0, 1)
        score, row = (A.cell_keys(q, self.offsets) @ emb.T / len(q)).max(-1)
        result = score.cpu().numpy(), row.cpu().numpy()
        self.cache[key] = result
        if len(self.cache) > self.capacity:
            self.cache.popitem(last=False)
        return result

    def resolve(self, cases):
        return {k: self.score(*k) for k in dict.fromkeys(cases)}


class StagedPools(PoolScores):
    """Reuse embeddings and transfer the results together, preserving pool GEMMs."""

    def resolve(self, cases):
        results, missing = {}, []
        for key in dict.fromkeys(cases):
            if key in self.cache:
                self.cache.move_to_end(key)
                results[key] = self.cache[key]
                self.hits += 1
            else:
                missing.append(key)
        self.misses += len(missing)
        if not missing:
            return results
        source = dict.fromkeys(p for q, donors in missing for p in (q, *donors))
        lookup = {p: i for i, p in enumerate(source)}
        dev = self.offsets.device
        poses = torch.as_tensor(np.stack([np.frombuffer(p, np.float32) for p in source]), device=dev)
        embed = A.cell_keys(poses, self.offsets)
        packed = torch.as_tensor([lookup[d] for _, donors in missing for d in donors], device=dev)
        scores, rows = [], []
        at = 0
        for q, donors in missing:
            end = at + len(donors)
            cand = embed.index_select(0, packed[at:end]).flatten(0, 1)
            s, r = (embed[lookup[q]] @ cand.T / poses.shape[1]).max(-1)
            scores.append(s)
            rows.append(r)
            at = end
        values, positions = torch.stack(scores).cpu().numpy(), torch.stack(rows).cpu().numpy()
        for i, k in enumerate(missing):
            row = values[i].copy(), positions[i].copy()
            results[k] = self.cache[k] = row
        while len(self.cache) > self.capacity:
            self.cache.popitem(last=False)
        return results


class Packet:
    def __init__(self, rows, device):
        self.rows = rows
        if not rows:
            return
        lane, time_, p, src, dst = zip(*rows)
        self.lane, self.time, self.src, self.dst = (
            torch.as_tensor(x, device=device, dtype=torch.long) for x in (lane, time_, src, dst))
        keys = sorted(set((b, t, phase) for b, t, phase, _, _ in rows))
        group = {k: i for i, k in enumerate(keys)}
        self.group = torch.as_tensor([group[(b, t, phase)] for b, t, phase, _, _ in rows], device=device)
        self.phases = torch.as_tensor(np.stack([np.frombuffer(k[2], np.float32) for k in keys]), device=device)
        self.q = self.phases[self.group]
        self.group_lane = np.array([x[0] for x in keys])
        self.group_time = torch.as_tensor([x[1] for x in keys], device=device)


def reference_route(mem, run, choices, offsets, cells, threshold, reach):
    gathered = []
    for b, t in choices:
        ident, index = run['phase_occurrence'][b, t]
        frames = run['phase_history'][ident]
        assert index == run['ts'][b, t]
        end = index - mem.window
        if end <= 0:
            continue
        score, d, slot = A.addresses(frames[index], frames[:end], offsets)
        local, _, _ = A.addresses(frames[index], frames[max(0, index - reach):index], offsets)
        keep = (score > threshold) & (score > local)
        data = zip(frames[d[keep]].cpu().numpy(), cells[slot[keep]].tolist(), cells[keep].tolist())
        for view, src, dst in data:
            gathered.append((b, t, view.tobytes(), src, dst))
    return Packet(gathered, offsets.device)


def cached_route(mem, run, choices, cells, threshold, reach, cache, view_index=None):
    unique = {}
    requested = []
    for b, t in choices:
        ident, index = run['phase_occurrence'][b, t]
        end = index - mem.window
        if end <= 0:
            continue
        if ident not in unique:
            trajectory = run['phase_history'][ident].cpu().numpy()
            poses, first, inverse = np.unique(trajectory, axis=0, return_index=True, return_inverse=True)
            nearby = None if view_index is None else view_index(poses)
            unique[ident] = list(map(np.ndarray.tobytes, poses)), first, inverse, nearby
        keys, first, inverse, nearby = unique[ident]
        if nearby is None:
            old = np.flatnonzero(first < end)
        else:
            candidates = np.asarray(nearby[inverse[index]], dtype=np.int64)
            old = candidates[first[candidates] < end]
        if not len(old):
            continue
        local = np.unique(inverse[max(0, index - reach):index])
        query = keys[inverse[index]]
        requested.append((b, t, keys, query, old, local))
    rows = []
    if isinstance(cache, PoolScores):
        ordered = [(b, t, (q, tuple(keys[i] for i in old)), (q, tuple(keys[i] for i in local)))
                   for b, t, keys, q, old, local in requested]
        computed = cache.resolve(case for _, _, a, b in ordered for case in (a, b))
        for b, t, old, local in ordered:
            score, matches = computed[old]
            nearby, _ = computed[local]
            for dst in np.flatnonzero((score > threshold) & (score > nearby)):
                donor, slot = divmod(int(matches[dst]), len(cells))
                rows.append((b, t, old[1][donor], int(cells[slot]), int(cells[dst])))
        return Packet(rows, cache.offsets.device)
    for start in range(0, len(requested), 48):
        cut = requested[start:start + 48]
        pairs = [(q, keys[i]) for _, _, keys, q, old, local in cut for i in np.union1d(old, local)]
        data = cache.fetch(pairs)
        for b, t, keys, q, old, local in cut:
            candidates = np.stack([data[(q, keys[i])][0] for i in old])
            best = candidates.argmax(0)
            score = candidates[best, np.arange(len(cells))]
            nearby = np.maximum.reduce([data[(q, keys[i])][0] for i in local])
            for dst in np.flatnonzero((score > threshold) & (score > nearby)):
                pose = keys[old[best[dst]]]
                src = data[(q, pose)][1][dst]
                rows.append((b, t, pose, int(cells[src]), int(cells[dst])))
    return Packet(rows, cache.offsets.device)


def grouped_reads(mem, bank, state, packet):
    """One matrix evaluation per donor and read time, then gather requested slots."""
    q = mem.phase_feature(bank, packet.phases)
    output = []
    for lane in np.unique(packet.group_lane):
        begin, end = packet.group_lane.searchsorted([lane, lane + 1])
        t, h = packet.group_time[begin:end], q[begin:end]
        mix = (h @ state['up'][lane]) * state['visible'][lane, t]
        base = torch.where(state['use_carry'][lane, t, None], h @ state['carried'][lane].T, h @ state['base'].T)
        output.append(base + mix @ state['residual'][lane])
    return torch.cat(output).unflatten(-1, (T3.SLOTS, mem.c))[packet.group, packet.src]


def make_reads(mem, run, packet, reader):
    slots = [r.clone() for r in run['reads_slots']]
    if packet.rows:
        for i, b in enumerate(run['bank']):
            slots[i][packet.lane, packet.time, packet.dst] = reader(mem, i, b['read_factors'], packet)
    return [mem.tokens(slot, run['fix']) for slot in slots]


def original_reads(mem, bank, state, p):
    return A.read_matching_slots(mem, bank, state, p.lane, p.time, p.q, p.src[:, None])[:, 0]


class Compare(A.AssociativeProbe):
    modes = ('reference_align', 'cached_align')

    def __init__(self, method='pair'):
        parts = T3.PL.load()
        code, world = parts['code'], parts['calib'].world.to(T3.DEV)
        super().__init__(code, world, json.loads(A.FIT.read_text())['null_score'], T3.CFG['eval']['reach'])
        cache_type = {'pair': PairScores, 'pool': PoolScores, 'staged': StagedPools}[method]
        self.cache = cache_type(self.offsets)
        self.all_cache = cache_type(self.offsets)
        self.memoize_pool = method != 'pair'
        if self.memoize_pool:
            self.modes += ('only_memo',)
        self.time = []
        self.disagreed = []

    def time_(self, tag, n, fn, *args):
        torch.cuda.synchronize()
        start = time.perf_counter()
        result = fn(*args)
        torch.cuda.synchronize()
        self.time.append({'stage': tag, 'requests': n, 'seconds': time.perf_counter() - start})
        return result

    @torch.autocast('cuda', enabled=False)
    def __call__(self, mem, run, _archive, _labels, choices):
        n = len(choices)
        old = self.time_('reference_route', n, reference_route, mem, run, choices, self.offsets,
                         self.cells, self.null, self.local_reach)
        new = self.time_('cached_route', n, cached_route, mem, run, choices, self.world_cells,
                         self.null, self.local_reach, self.cache)
        ref = self.time_('reference_read', n, make_reads, mem, run, old, original_reads)
        fast = self.time_('cached_read', n, make_reads, mem, run, new, grouped_reads)
        a, b = set(old.rows), set(new.rows)
        self.disagreed.append((len(a), len(b), len(a & b)))
        every = list(run['phase_occurrence'])
        all_rows = self.time_('all_route', len(every), cached_route, mem, run, every, self.world_cells,
                              self.null, self.local_reach, self.all_cache)
        self.time_('all_read', len(every), make_reads, mem, run, all_rows, grouped_reads)
        output = {'reference_align': ref, 'cached_align': fast}
        if self.memoize_pool:
            output['only_memo'] = self.time_('memo_read', n, make_reads, mem, run, new, original_reads)
            self.time_('all_memo_read', len(every), make_reads, mem, run, all_rows, original_reads)
        return output


def report(probe, label):
    with np.load(T3.OUT / f'eval_{label}.npz') as data, np.load(A.HERE / 'run/eval_associative.npz') as past:
        for name in ('ep', 'ts', 'count_archived_exact_pose', 'count_archived_unseen_pose', 'count_new'):
            np.testing.assert_array_equal(data[name], past[name])
        ep = data['ep']
        draw = np.random.default_rng(291129).integers(1 << 30, size=(6000, len(np.unique(ep))))
        keys = ('archived_exact_pose', 'archived_unseen_pose', 's0_archived_unseen_pose', 'new', 'full', 'lighting')
        effects = {}
        pairs = [('cached_align', 'reference_align'), ('cached_align', 'memory'), ('reference_align', 'memory')]
        if probe.memoize_pool:
            pairs.append(('only_memo', 'reference_align'))
        for a, b in pairs:
            effects[f'{a}_vs_{b}'] = {k: T3.paired(data[f'{a}/{k}'], data[f'{b}/{k}'], ep, draw) for k in keys}
        effects['reproduced_proof'] = {k: T3.paired(data[f'reference_align/{k}'], past[f'local_competition/{k}'], ep, draw)
                                       for k in keys}
    by_stage = {}
    for group in sorted({r['stage'] for r in probe.time}):
        rows = [r for r in probe.time if r['stage'] == group]
        by_stage[group] = {'ms_per_request': 1000 * sum(r['seconds'] for r in rows) / sum(r['requests'] for r in rows),
                           'requests': sum(r['requests'] for r in rows)}
    output = dict(panel=dict(episodes=len(np.unique(ep)), requests=len(ep)), effects=effects, timings=by_stage,
                  route_counts=list(map(sum, zip(*probe.disagreed))),
                  cache={'sampled': [probe.cache.hits, probe.cache.misses],
                         'all': [probe.all_cache.hits, probe.all_cache.misses]})
    name = {'aligned_pool': 'paired_pool_replay.json', 'aligned_staged': 'paired_staged_replay.json'}.get(
        label, 'paired_replay.json')
    (HERE / name).write_text(json.dumps(output, indent=2) + '\n')
    print(json.dumps(output), flush=True)


def time_history():
    """Price the phase-log update, which the paired denoiser run shares."""
    policy = Compare('staged')
    parts = T3.PL.load()
    mem = SimpleNamespace(code=parts['code'].W)
    checkpoint = torch.load(T3.ROOT / T3.CFG['start'], map_location='cpu', weights_only=False)
    cfg = checkpoint['cfg']
    del checkpoint
    e = T3.CFG['eval']
    dev = [episode for episode in T3.D.load_split(cfg)['dev'] if episode.T >= 256]
    episodes = [dev[i] for i in np.random.default_rng(e['seed']).choice(len(dev), e['episodes'], replace=False)]
    stream = T3.PR.PosStreams(episodes, cfg['data']['streams'], T3.CTX_P, seed=e['seed'],
                             targets_offsets=T3.D.frame_offsets(episodes))
    labels, origins = T3.AU.parts_from_dev(episodes)
    lanes = np.array_split(np.arange(cfg['data']['streams']), cfg['data']['accumulate_at_64'])
    seconds, frames = 0., 0
    for t in range(e['chunks']):
        chunk = stream.next(64)
        p = T3.positions(chunk, labels, origins)
        uid = torch.as_tensor(chunk['episode'], device=T3.DEV)
        valid = torch.as_tensor(chunk['valid'], device=T3.DEV)
        for index in lanes:
            data = dict(pos=p[index], uid=uid[index], valid=valid[index])
            torch.cuda.synchronize()
            start = time.perf_counter()
            policy.observe(mem, data)
            torch.cuda.synchronize()
            if t >= e['warm']:
                seconds += time.perf_counter() - start
                frames += len(data['phase_occurrence'])
    result = {'frames': frames, 'seconds': seconds, 'ms_per_frame': 1000*seconds/frames}
    (HERE / 'history_timing.json').write_text(json.dumps(result, indent=2) + '\n')
    print(result, flush=True)


if __name__ == '__main__':
    method = sys.argv[1] if len(sys.argv) > 1 else 'pair'
    if method == 'history':
        time_history()
    else:
        checkpoint = T3.OUT / 'model_3000.pt'
        T3.OUT = HERE / 'run'
        probe = Compare(method)
        label = 'aligned_cost' if method == 'pair' else 'aligned_' + method
        T3.evaluate(checkpoint, label, read_probe=probe)
        report(probe, label)
