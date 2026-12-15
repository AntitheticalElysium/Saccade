"""Live minimum-interference writer for a bounded set of learned place addresses."""
from importlib import import_module

import torch
from torch.nn import functional as F

from saccade import model as M
from .bank import CAPACITY, tags

Packed = import_module("artifacts.experiments.20261211_linear_capacity.packed_stream").PackedStream


class CodedStream(M.PlaceStream):
    """FP16 coefficient rows, with the learned route and delayed writes used by training."""

    index = Packed.index

    def __init__(self, mem, n, device):
        M.PlaceReads.__init__(self, mem, {})
        self.book = mem.address_codes
        self.capacity, self.directions = self.book.shape
        self.banks, self.width = len(mem.stores), M.SLOTS * mem.c
        self.tags = torch.zeros(n, self.capacity, len(mem.location.W), device=device)
        self.count = torch.zeros(n, dtype=torch.long, device=device)
        self.mass = torch.zeros(n, self.banks, self.capacity, device=device)
        self.assigned = torch.full_like(self.mass, -1, dtype=torch.int32)
        self.coefficients = torch.zeros(n, self.banks, self.directions, self.width, device=device, dtype=torch.float16)
        self.uid = torch.full_like(self.count, -1)
        self.seen = torch.empty(n, 0, 4, device=device, dtype=torch.long)
        self.pending, self.capture, self.values = [], None, None
        self.shared = False

    def fork(self):
        branch = super().fork()
        self.shared = branch.shared = True
        return branch

    def own(self):
        if self.shared:
            for name in ("coefficients", "assigned", "count", "tags", "mass"):
                setattr(self, name, getattr(self, name).clone())
            self.shared = False

    def bank_bytes(self):
        return sum(t.numel() * t.element_size() for t in
                   (self.coefficients, self.tags, self.count, self.assigned, self.mass)) // len(self.count)

    def _candidate_energy(self, matrix, values, start, stop):
        predicted = self.book[start:stop] @ matrix
        return (predicted - values[:, None]).square().sum(-1)

    def _write(self, writes, old_uid, old_tag):
        self.own()
        lane = torch.arange(len(self.uid), device=self.uid.device)
        slots, known = self.index(lane, old_tag)
        valid = old_uid[:, 0] == self.uid
        new = valid & ~known
        if (new & (self.count >= self.capacity)).any():
            raise OverflowError("The compact experimental bank has exhausted its address directory")
        slots = torch.where(new, self.count, slots)
        self.tags[lane[new], slots[new]] = old_tag[new]
        self.count += new
        banks = torch.arange(self.banks, device=lane.device)
        values = torch.stack([v[:, 0] for _, v, _ in writes], 1).float()
        weights = torch.stack([w[:, 0] for _, _, w in writes], 1).float()
        for i, slot in zip(lane[valid].tolist(), slots[valid].tolist()):
            if slot < self.directions:
                self.assigned[i, :, slot] = slot
                previous = self.coefficients[i, :, slot].float()
                total = self.mass[i, :, slot] + weights[i]
                fraction = (weights[i] / total.clamp_min(1e-12))[:, None]
                self.coefficients[i, :, slot] = (previous + fraction * (values[i] - previous)).half()
            else:
                matrix = self.coefficients[i].float()
                assigned = self.assigned[i, :, slot]
                if new[i]:
                    start = slot // self.directions * self.directions
                    stop = min(start + self.directions, self.capacity)
                    energy = self._candidate_energy(matrix, values[i], start, stop)
                    candidates = torch.arange(start, stop, device=lane.device)
                    used = self.assigned[i, :, start:stop]
                    energy.masked_fill_((used[:, :, None] == candidates).any(1), torch.inf)
                    assigned = energy.argmin(-1) + start
                    self.assigned[i, :, slot] = assigned
                code = self.book[assigned.long()]
                previous = (code[:, None] @ matrix)[:, 0]
                total = self.mass[i, :, slot] + weights[i]
                correction = (weights[i] / total.clamp_min(1e-12))[:, None] * (values[i] - previous)
                self.coefficients[i] = torch.baddbmm(matrix, code[:, :, None], correction[:, None]).half()
            self.mass[i, banks, slot] = total

    def _query(self, lane, slots, hit, phase):
        rows = []
        for s, store in enumerate(self.mem.stores):
            features = self.mem.feature(s, phase)
            prior = features @ store.W2_0.T
            ids = self.assigned[lane, s, slots].long().clamp_min(0)
            mean = self.coefficients[lane, s, ids.clamp_max(self.directions - 1)].float()
            dense = ids >= self.directions
            # Reuse a lane's coefficients across all requested donor groups.
            for i in lane[dense].unique().tolist():
                use = dense & (lane == i)
                mean[use] = self.book[ids[use]] @ self.coefficients[i, s].float()
            mass = (features.square().sum(-1) * self.mass[lane, s, slots] * hit)[:, None]
            rows.append(((self.mem.lam * prior + mass * mean) / (self.mem.lam + mass)).unflatten(-1, (M.SLOTS, self.mem.c)))
        return torch.stack(rows, 1)

    @torch.no_grad()
    def read(self, pos, ts, uid, fix):
        self.frame = pos, ts, uid
        self.tag = tags.phase_tag(self.mem.location, pos)[:, 0]
        phase = self.mem.location.phase(pos)[:, 0]
        lane = torch.arange(len(pos), device=pos.device)
        reset = self.uid != uid[:, 0]
        if reset.any():
            self.own()
            self.count[reset] = 0
            self.assigned[reset] = -1
            self.mass[reset] = 0
            self.coefficients[reset] = 0
        self.uid = uid[:, 0]
        supported, aligned = self.mem.route(self.seen, uid, ts, pos, torch.ones_like(ts, dtype=torch.bool))
        unsupported = (~supported)[..., None] & F.pad(self.mem.location.world, (0, 1))
        with torch.autocast(pos.device.type, enabled=False):
            if len(self.pending) > self.mem.window:
                self._write(*self.pending.pop(0))
            slots, hit = self.index(lane, self.tag)
            result = self._query(lane, slots, hit, phase)
            if aligned is not None:
                donor_lane = torch.empty_like(aligned.g_time)
                for i, lo, hi in aligned.bounds:
                    donor_lane[lo:hi] = i
                slots, hit = self.index(donor_lane, aligned.source_tag)
                donors = self._query(donor_lane, slots, hit, aligned.g_phase)
                result[aligned.lane, :, aligned.dst] = donors[aligned.group, :, aligned.src]
                unsupported[aligned.lane, aligned.time, aligned.dst] = False
        prior = torch.stack([self.mem.feature(s, phase) @ store.W2_0.T for s, store in enumerate(self.mem.stores)], 1)
        values = torch.where(unsupported[:, :, :, None], prior.unflatten(-1, (M.SLOTS, self.mem.c)), result)
        self.values = [value.flatten(-2)[:, None] for value in values.unbind(1)]
        self.look(fix)

    @torch.no_grad()
    def commit(self):
        super().commit()
        writes, uid = self.pending.pop()
        self.pending.append((writes, uid, self.tag))
