"""Learned decoded-space range queries, scored against staged phase alignment."""

from collections import defaultdict
import importlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
import torch

C = importlib.import_module('artifacts.experiments.20261129_t3_aligned_cost.replay')
T3 = C.T3
HERE = Path(__file__).resolve().parent


class IndexProbe(C.Compare):
    modes = ('staged_align', 'view_tree', 'cell_tree')

    def __init__(self):
        super().__init__('staged')
        self.modes = type(self).modes
        self.view_caches = (C.StagedPools(self.offsets), C.StagedPools(self.offsets))
        parts = T3.PL.load()
        self.decoder = parts['code'].wp().cpu().numpy()
        self.offset2 = self.offsets.cpu().numpy() @ self.decoder.T
        # Both sizes come from the learned camera, including its existing tolerance.
        self.radius = float(T3.PL.WIDTH)
        self.span = np.ptp(self.offset2, axis=0) + self.radius
        self.matches = defaultdict(lambda: [0, 0, 0])
        self.cell_candidates = [0, 0]

    def view_neighbors(self, poses):
        centres = (poses @ self.decoder.T) / self.span
        return cKDTree(centres).query_ball_point(centres, 1., p=np.inf, return_sorted=True)

    def route_cells(self, mem, run, choices):
        request = defaultdict(list)
        for b, t in choices:
            i, index = run['phase_occurrence'][b, t]
            if index - mem.window > 0:
                request[i].append((b, t, index))
        result = []
        c = len(self.world_cells)
        for ident, rows in request.items():
            poses, first, inverse = np.unique(run['phase_history'][ident].cpu().numpy(),
                                              axis=0, return_index=True, return_inverse=True)
            q_ids = np.unique([inverse[r[2]] for r in rows])
            keys = [p.tobytes() for p in poses]
            addresses = (poses @ self.decoder.T)[:, None, :] + self.offset2
            tree = cKDTree(addresses.reshape(-1, 2))
            neighbors = tree.query_ball_point(addresses[q_ids].reshape(-1, 2), self.radius,
                                              p=np.inf, return_sorted=True)
            ph = torch.as_tensor(poses, device=self.offsets.device)
            embed = C.A.cell_keys(ph, self.offsets).cpu().numpy().reshape(len(poses)*c, -1)
            scores = {}
            for qi, p in enumerate(q_ids):
                options = neighbors[qi*c : (qi+1)*c]
                width = max(map(len, options))
                idx = np.full((c, width), -1, dtype=np.int64)
                sim = np.full((c, width), -np.inf, dtype=np.float32)
                for dst, admissible in enumerate(options):
                    idx[dst, :len(admissible)] = admissible
                    sim[dst, :len(admissible)] = (embed[admissible] @ embed[p*c+dst]) / ph.shape[-1]
                    self.cell_candidates[0] += len(admissible)
                    self.cell_candidates[1] += 1
                scores[p] = idx, sim
            order = np.arange(c)
            for b, t, index in rows:
                idx, sim = scores[inverse[index]]
                view = idx // c
                valid = idx >= 0
                written = valid & (first[view] < index - mem.window)
                local_poses = np.zeros(len(poses), dtype=bool)
                local_poses[inverse[max(0,index-self.local_reach):index]] = True
                local = np.where(valid & local_poses[view], sim, -np.inf).max(-1)
                archive = np.where(written, sim, -np.inf)
                best = archive.argmax(-1)
                v = archive[order, best]
                for dst in np.flatnonzero((v > self.null) & (v > local)):
                    donor, src = divmod(int(idx[dst,best[dst]]), c)
                    result.append((b,t,keys[donor],int(self.world_cells[src]),int(self.world_cells[dst])))
        return C.Packet(result, self.offsets.device)

    def packet(self, mem, run, choices, tag, all_frames=False):
        if tag == 'cell_tree':
            return self.route_cells(mem, run, choices)
        if tag == 'view_tree':
            cache, selection = self.view_caches[int(all_frames)], self.view_neighbors
        else:
            cache, selection = (self.all_cache if all_frames else self.cache), None
        return C.cached_route(mem, run, choices, self.world_cells, self.null,
                              self.local_reach, cache, selection)

    @torch.autocast('cuda', enabled=False)
    def __call__(self, mem, run, _archive, labels, choices):
        whole = list(run['phase_occurrence'])
        result = {}
        phase_first = {}
        offsets = C.A.A.OFFSETS
        for tag in self.modes:
            packet = self.time_(tag + '_sampled_route', len(choices), self.packet, mem, run, choices, tag)
            result[tag] = C.make_reads(mem, run, packet, C.grouped_reads)
            for b, t, donor, src, dst in packet.rows:
                ident, index = run['phase_occurrence'][b, t]
                if ident not in phase_first:
                    phase_first[ident] = {}
                    for j, row in enumerate(run['phase_history'][ident].cpu().numpy()):
                        phase_first[ident].setdefault(row.tobytes(), j)
                earlier = phase_first[ident][donor]
                assert earlier <= index - mem.window - 1
                lab = labels[int(run['ep'][b, t])]
                self.matches[tag][0] += 1
                if lab['kind'][index, dst] == 2:
                    self.matches[tag][1] += 1
                    if np.array_equal(lab['pos'][index] + offsets[dst], lab['pos'][earlier] + offsets[src]):
                        self.matches[tag][2] += 1
            every = self.time_(tag + '_all_route', len(whole), self.packet, mem, run, whole, tag, True)
            self.time_(tag + '_all_read', len(whole), C.make_reads, mem, run, every, C.grouped_reads)
        return result


def report(p):
    with np.load(T3.OUT/'eval_index.npz') as a, np.load(C.HERE/'run/eval_aligned_staged.npz') as ref:
        for k in ('ep', 'ts', 'count_archived_exact_pose', 'count_archived_unseen_pose', 'count_new'):
            np.testing.assert_array_equal(a[k], ref[k])
        ep = a['ep']
        draws = np.random.default_rng(291130).integers(1 << 30, size=(6000,len(np.unique(ep))))
        groups = ('full', 'archived', 'archived_exact_pose', 'archived_unseen_pose',
                  's0_archived_unseen_pose', 'new')
        outcome = {tag: {k: T3.paired(a[f'{tag}/{k}'], a[f'{b}/{k}'], ep, draws) for k in groups}
                   for tag, b in [('staged_align','memory'),('view_tree','staged_align'),('cell_tree','staged_align')]}
    times = {}
    for stage in sorted({row['stage'] for row in p.time}):
        group = [r for r in p.time if r['stage'] == stage]
        times[stage] = 1000*sum(r['seconds'] for r in group)/sum(r['requests'] for r in group)
    result = dict(quality=outcome, ms_per_request=times,
                  selected_archived_correct=p.matches,
                  mean_cell_candidates=p.cell_candidates[0]/max(p.cell_candidates[1],1),
                  radius=p.radius, footprint=p.span.tolist())
    (HERE/'results.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    weights = T3.OUT/'model_3000.pt'
    T3.OUT = HERE/'run'
    probe = IndexProbe()
    T3.evaluate(weights, 'index', read_probe=probe)
    report(probe)
