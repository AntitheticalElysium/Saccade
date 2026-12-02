"""Defer a run of identical write keys using its exact sufficient statistics."""

import time

import torch

from .update import apply_sparse, change_covariance, project_rows


class GroupedWrites:
    def __init__(self, place, lanes, value_width, compact=False, state=None):
        self.place = place
        self.state = place.empty(lanes, value_width) if state is None else state
        self.p, self.w = self.state['P'], self.state['W']
        device = self.p.device
        cells = place.nW
        self.count = torch.zeros(lanes, device=device, dtype=torch.long)
        self.where = torch.zeros(lanes, 2, device=device, dtype=torch.long)
        self.ph = torch.zeros(lanes, place.Nh, cells, device=device, dtype=torch.float64)
        self.gram = torch.zeros(lanes, cells, cells, device=device, dtype=torch.float64)
        self.initial_at_key = torch.zeros(lanes, cells, value_width, device=device)
        self.total = torch.zeros(lanes, cells, value_width, device=device, dtype=torch.float64)
        self.eye = torch.eye(cells, device=device, dtype=torch.float64)
        self.prior = torch.eye(place.Nh, device=device, dtype=torch.float64) / place.eps2
        self.compact = compact
        if compact:
            self.mapping = torch.full((lanes, place.Nh), -1, device=device, dtype=torch.long)
            self.n_features = torch.zeros(lanes, device=device, dtype=torch.long)

    def align_keys(self, ids, key):
        mapped = self.mapping.gather(1, ids.flatten(1)).reshape_as(ids)
        return mapped.clamp_min(0), key * (mapped >= 0)

    def active_width(self, lanes):
        count = int(self.n_features[lanes].max().clamp_min(1))
        return min(self.place.Nh, ((count + 127) // 128) * 128)

    def register_keys(self, lanes, ids, key, width_hint=None):
        width = self.place.Nh
        mask = torch.zeros(len(lanes), width + 1, device=ids.device, dtype=torch.bool)
        mask.scatter_(1, torch.where(key > 0, ids, width).flatten(1), True)
        existing = self.mapping[lanes]
        fresh = mask[:, :width] & (existing < 0)
        mapping = torch.where(fresh, fresh.cumsum(1) + self.n_features[lanes, None] - 1, existing)
        self.mapping[lanes] = mapping
        self.n_features[lanes] += fresh.sum(1)
        local = mapping.gather(1, ids.flatten(1)).reshape_as(ids)
        return local.clamp_min(0), self.active_width(lanes) if width_hint is None else width_hint

    def factors(self, lanes=None):
        gram, count, total, initial = self.gram, self.count, self.total, self.initial_at_key
        if lanes is not None:
            gram, count, total, initial = gram[lanes], count[lanes], total[lanes], initial[lanes]
        count_ = count.clamp_min(1).to(torch.float64)[:, None, None]
        m = gram + self.eye / count_
        lower, info = torch.linalg.cholesky_ex(m)
        self.check_innovation(info)
        err = (total / count_ - initial) * (count > 0)[:, None, None]
        residual = torch.linalg.solve_triangular(lower, err, upper=False)
        return lower, residual

    def check_innovation(self, info):
        if bool(info.any()):
            raise FloatingPointError('grouped: non-positive innovation')

    def commit(self, lanes, width_hint=None, factors=None):
        if not len(lanes):
            return
        l_, r_ = self.factors(lanes) if factors is None else (x[lanes] for x in factors)
        width = (self.active_width(lanes) if self.compact else self.place.Nh) if width_hint is None else width_hint
        u = torch.linalg.solve_triangular(l_, self.ph[lanes, :width].mT, upper=False).mT
        self.w[lanes, :width] = self.w[lanes, :width] + u.float() @ r_.float()
        change_covariance(self.p, u, 'split5', lane_map=lanes)
        self.count[lanes] = 0

    def reset(self, valid, uid):
        old_uid = self.state['uid']
        reset = valid & (old_uid != uid)
        if bool(reset.any()):
            self.reset_lanes(reset, uid)
            return int(reset.sum())
        return 0

    def reset_lanes(self, lanes, uid):
        self.w[lanes], self.p[lanes], self.state['uid'][lanes] = 0, self.prior, uid[lanes]
        self.count[lanes] = 0
        if self.compact:
            self.mapping[lanes] = -1
            self.n_features[lanes] = 0
            self.ph[lanes] = 0

    def write(self, position, ids, key, value, valid):
        changed = valid & (self.count > 0) & (position != self.where).any(-1)
        self.commit(changed.nonzero(as_tuple=True)[0])
        started = (valid & (self.count == 0)).nonzero(as_tuple=True)[0]
        self.accumulate(position, ids, key, value, valid, started)

    def accumulate(self, position, ids, key, value, valid, started, width_hint=None):
        if len(started):
            i, h = ids[started], key[started]
            width = self.place.Nh
            if self.compact:
                i, width = self.register_keys(started, i, h, width_hint)
            ph = project_rows(self.p, i, h, started, width).mT
            m = apply_sparse(i, h, ph)
            self.gram[started] = 0.5 * (m + m.mT)
            self.ph[started, :width] = ph
            self.initial_at_key[started] = self.place.recall(self.w[started], i, h)
            self.total[started] = 0
            self.where[started] = position[started]
        self.total.add_(value.double() * valid[:, None, None])
        self.count.add_(valid.long())

    def read(self, ids, key, factors=None):
        if self.compact:
            ids, key = self.align_keys(ids, key)
        lower, residual = self.factors() if factors is None else factors
        cross = apply_sparse(ids, key, self.ph)
        adjusted = torch.linalg.solve_triangular(lower, cross.mT, upper=False).mT
        return self.place.recall(self.w, ids, key) + adjusted.float() @ residual.float()

    def original_order(self):
        p, w = self.p.cpu(), self.w.cpu()
        if not self.compact:
            return w, p
        mapped = self.mapping.cpu()
        prior = self.prior.cpu()
        out_p = prior.expand_as(p).clone()
        out_w = torch.zeros_like(w)
        for b in range(len(mapped)):
            old = (mapped[b] >= 0).nonzero(as_tuple=True)[0]
            new = mapped[b, old]
            out_p[b, old[:, None], old] = p[b, new[:, None], new]
            out_w[b, old] = w[b, new]
        return out_w, out_p


def observe(probe, mem, run):
    torch.cuda.synchronize()
    started = time.perf_counter()
    if probe.place is None:
        probe.place = probe.make_place(mem)
        assert torch.equal(probe.place.Wc, mem.code)
    t3 = probe.api
    p = t3.CTX_P
    place, B, L = probe.place, *run['uid'].shape
    value_width = len(mem.banks) * mem.c
    microbatch = run['microbatch']
    if microbatch not in probe.lanes:
        probe.lanes[microbatch] = GroupedWrites(place, B, value_width, compact=probe.backend == 'active')
    state = probe.lanes[microbatch]
    donor_pos, keys, strengths, write_idx, read_idx, values, wrote = probe.frame_inputs(mem, run)
    out = torch.zeros(B, L, place.nW, value_width, device=state.p.device)
    for t in range(L - p):
        j = p + t
        valid = run['valid'][:, j]
        probe.resets += state.reset(valid, run['uid'][:, j])
        i, q = write_idx[:, t], read_idx[:, t]
        state.write(donor_pos[:, t], keys[i], strengths[i], values[:, t], wrote[:, t])
        out[:, j] = state.read(keys[q], strengths[q]) * valid[:, None, None]
    run['world_values'] = out
    torch.cuda.synchronize()
    probe.timings.append({'lanes': B, 'steps': L - p, 'seconds': time.perf_counter() - started})
    probe.nt += B * (L - p)
