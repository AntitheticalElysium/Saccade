"""Plan geometry from a chunk, then replay its causal all-write updates."""

import time

import numpy as np
import torch

from .grouped import GroupedWrites


class ScheduledWrites(GroupedWrites):
    def __init__(self, place, lanes, value_width, state=None):
        super().__init__(place, lanes, value_width, compact=True, state=state)
        self.bad = torch.zeros((), device=self.p.device, dtype=torch.bool)
        self.cached = None

    def check_innovation(self, info):
        self.bad.logical_or_(info.any())

    def validate(self):
        if bool(self.bad):
            raise FloatingPointError('scheduled bank: non-positive innovation')

    def plan(self, pos, key_ids, key_vals, write_index, wrote, uid, valid):
        # Geometry needs neither stored values nor current or future payloads.
        # Transfer small geometry arrays once per chunk.
        width = self.place.Nh
        before = torch.cat((self.where, self.count[:, None], self.state['uid'][:, None],
                            (self.mapping >= 0).long()), 1).cpu().numpy()
        flags = torch.cat((pos, write_index[..., None], uid[..., None], wrote[..., None],
                           valid[..., None]), -1).cpu().numpy()
        support = torch.where(key_vals > 0, key_ids, width).flatten(1).cpu().numpy()
        place, counts, episode, seen = before[:, :2], before[:, 2], before[:, 3], before[:, 4:]
        seen = np.pad(seen.astype(bool), ((0, 0), (0, 1)))
        dims = seen.sum(1)

        def bucket(rows):
            n = int(dims[rows].max()) if len(rows) else 0
            return min(width, max(128, ((n + 127) // 128) * 128))

        indices, ranges, sizes = [], [], []
        previous = 0
        for t in range(flags.shape[1]):
            xy, write_at, uid_, write, valid_ = (flags[:, t, :2], flags[:, t, 2], flags[:, t, 3],
                                                  flags[:, t, 4].astype(bool), flags[:, t, 5].astype(bool))
            reset = np.flatnonzero(valid_ & (episode != uid_))
            episode[reset] = uid_[reset]
            counts[reset] = 0
            seen[reset] = False
            dims[reset] = 0
            commit = np.flatnonzero(write & (counts > 0) & (xy != place).any(-1))
            commit_width = bucket(commit)
            counts[commit] = 0
            start = np.flatnonzero(write & (counts == 0))
            seen[start[:, None], support[write_at[start]]] = True
            dims[start] = seen[start, :width].sum(1)
            start_width = bucket(start)
            place[start] = xy[start]
            counts += write
            ends = np.cumsum([len(reset), len(commit), len(start)]) + previous
            ranges.append((previous, *ends.tolist()))
            previous = ends[-1]
            indices.extend((reset, commit, start))
            sizes.append((commit_width, start_width))
        packed = torch.as_tensor(np.concatenate(indices), device=pos.device, dtype=torch.long)
        return [(packed[a:b], packed[b:c], packed[c:d], cw, sw)
                for (a, b, c, d), (cw, sw) in zip(ranges, sizes)]

    def run_chunk(self, pos, keys, strengths, write_index, read_index, values, wrote, uid, valid):
        events = self.plan(pos, keys, strengths, write_index, wrote, uid, valid)
        out, resets = [], 0
        for t, (reset, commit, start, commit_width, start_width) in enumerate(events):
            if len(reset):
                self.reset_lanes(reset, uid[:, t])
                resets += len(reset)
            self.commit(commit, width_hint=commit_width, factors=self.cached)
            w, r = write_index[:, t], read_index[:, t]
            self.accumulate(pos[:, t], keys[w], strengths[w], values[:, t], wrote[:, t], start, start_width)
            self.cached = self.factors()
            out.append(self.read(keys[r], strengths[r], self.cached) * valid[:, t, None, None])
        self.validate()
        return torch.stack(out, 1), resets


def observe(probe, mem, run):
    torch.cuda.synchronize()
    started = time.perf_counter()
    if probe.place is None:
        probe.place = probe.make_place(mem)
        assert torch.equal(probe.place.Wc, mem.code)
    p = probe.api.CTX_P
    place, lanes, length = probe.place, *run['uid'].shape
    width = len(mem.banks) * mem.c
    m = run['microbatch']
    if m not in probe.lanes:
        probe.lanes[m] = ScheduledWrites(place, lanes, width)
    state = probe.lanes[m]
    pos, keys, strengths, write, read, values, wrote = probe.frame_inputs(mem, run)
    out, resets = state.run_chunk(pos, keys, strengths, write, read, values, wrote, run['uid'][:, p:],
                                  run['valid'][:, p:])
    run['world_values'] = torch.cat((out.new_zeros(lanes, p, place.nW, width), out), 1)
    torch.cuda.synchronize()
    probe.timings.append({'lanes': lanes, 'steps': length - p, 'seconds': time.perf_counter() - started})
    probe.resets += resets
    probe.nt += lanes * (length - p)
