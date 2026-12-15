"""Frozen pre-integration streaming comparator from 2daf8800."""
import copy
import torch
from torch.nn import functional as F
from saccade.model import PlaceReads, SLOTS


class LegacyStream(PlaceReads):
    """The place memory of live or dreamed streams, one frame at a time (decision 6; the controlled dreams' Stream,
    20261130_t3_integrated/dream.py): read() writes the frame leaving the window and reads this one cell by cell; the
    denoiser's passes add the reads; during the context pass (context_pass) the writing layers' hidden states are kept
    and commit() makes them a pending write. fork(): copy-on-write, for dreams (real entries never change)."""

    def __init__(self, mem, n, device):
        st = mem.empty(n, 0, device)
        super().__init__(mem, {})
        self.P, self.Wd, self.uid, self.seen = st["P"], st["Wd"], st["uid"], st["seen"]
        self.pending, self.capture, self.values = [], None, None

    def fork(self):
        z = copy.copy(self)
        z.pending = list(self.pending)
        return z

    @torch.no_grad()
    def read(self, pos, ts, uid, fix):
        """The frame's reads: positions pos [B, 1, 2], times ts and episodes uid [B, 1], fixations fix [B, 1, 2]."""
        mem, dev = self.mem, pos.device
        self.frame = (pos, ts, uid)
        leaving = self.pending.pop(0) if len(self.pending) > mem.window else None
        two = torch.ones(len(pos), 2, dtype=torch.bool, device=dev)
        supported, a = mem.route(self.seen, uid, ts, pos, two[:, :1])
        if a is not None:
            a.g_time = torch.ones_like(a.g_time)                         # the read is the solve's frame 1
        block = (~supported)[..., None] & F.pad(mem.location.world, (0, 1))
        if a is not None:
            block[a.lane, a.time, a.dst] = False
        values, P, Wd = [], [], []
        for s in range(len(mem.stores)):
            with torch.autocast(dev.type, enabled=False):
                q = mem.feature(s, mem.location.phase(pos))
                if leaving is None:
                    keys, vals, wts, wrote = torch.zeros_like(q), q.new_zeros(len(q), 1, SLOTS * mem.c), q.new_ones(len(q), 1), ~two[:, :1]
                else:
                    keys, vals, wts = leaving[0][s]
                    wrote = leaving[1] == uid
                m, st, f = mem.solve(s, keys, vals, wts, wrote, uid, uid.expand(-1, 2), two,
                                     {"P": self.P[:, s], "Wd": self.Wd[:, s], "uid": self.uid}, q.expand(-1, 2, -1), 1)
                m = m[:, 1:].unflatten(-1, (SLOTS, mem.c))
                if a is not None:
                    m = m.clone()
                    m[a.lane, a.time, a.dst] = mem.read(s, f, a)
            empty = (q @ mem.stores[s].W2_0.T).unflatten(-1, (SLOTS, mem.c))   # under the caller's autocast, as trained
            values.append(torch.where(block[..., None], empty, m).flatten(-2))
            P.append(st["P"]), Wd.append(st["Wd"])
        self.P, self.Wd, self.uid, self.values = torch.stack(P, 1), torch.stack(Wd, 1), st["uid"], values
        self.look(fix)

    def look(self, fix):
        """Where the frame's glimpse tokens read: its fixation [B, 1, 2] (the eye may choose it between the stages)."""
        self.fix, self.reads = fix, {s: self.mem.tokens(v, fix) for s, v in enumerate(self.values)}

    def __call__(self, i, x):
        if self.capture is not None and i % self.mem.share == 0:
            self.capture[i // self.mem.share] = x[:, :, :NT]
        return super().__call__(i, x)

    @torch.no_grad()
    def commit(self):
        """The context pass's hidden states -> this frame's pending write (written when it leaves the window)."""
        (pos, ts, uid), mem = self.frame, self.mem
        writes = []
        for s, h in enumerate(self.capture):
            v = mem.value(s, h, self.fix)
            with torch.autocast(pos.device.type, enabled=False):
                writes.append((mem.feature(s, mem.location.phase(pos)), v, mem.weight(s, v)))
        self.pending.append((writes, uid))
        self.seen = torch.cat([self.seen, torch.cat([uid[..., None], ts[..., None], pos], -1)], 1)
        self.capture = None
