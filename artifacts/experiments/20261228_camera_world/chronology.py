"""One possible integration of a delayed pose revision.

Every 64-frame span sees its own past as of that instant. The real sensory
rows are immutable. Store only the corrected positions of older evidence.
The denoiser still trains through a whole 256 frames in one temporal pass.
"""

import copy
import contextlib
from unittest.mock import patch
import torch
from torch.nn import functional as F
import session as S
from local import O, M, PRE
import walk3


def working(st):
    other = copy.copy(st)
    for name in ("world", "life", "eye", "point", "look", "ahead", "camera_var"):
        setattr(other, name, getattr(st, name).clone())
    return other


@torch.no_grad()
def file(store, s, packet):
    store.point[:, s] = M.SP.point(packet)
    store.eye[:, s] = M.SP.eye(packet)
    store.ahead[:, s] = F.normalize(M.SP.view(packet)[..., 2, :3], dim=-1)


@torch.no_grad()
def settle(store, history, packet, block):
    # Never pass forecast scores through a backward-smoothed history.
    # The internal measurement covariance (including what visual evidence
    # revealed) is appropriate here, not the causal forecast covariance.
    n = block.n
    cross, bp = block.read.linearization
    now = (block.post, block.p.detach(), block.convert(cross[:n]), bp[:n], block.u, block.d, block.first)
    floor = getattr(store, "first_observation", PRE)
    available = min(64, store.t - floor)
    if history.previous is not None and available > 0:
        entries = tuple(torch.cat([x[:, -available:], y], 1) for x, y in zip(history.previous, now))
    else:
        entries = now
    x, P, forecast, cov, u, depth, reset = entries
    X, V = walk3.settle(x, P, forecast, cov, u, reset)
    a = slice(store.t + block.u.shape[1] - u.shape[1], store.t + block.u.shape[1])
    assert a.start >= floor and a.stop <= store.point.shape[1]
    # Do not reuse a smoothed position as a new measurement at the next boundary.
    store.camera_var[:, a] = V.diagonal(dim1=-2, dim2=-1)[..., :2].mean(-1)
    packet = O.pack(X, depth, u)
    file(store, a, packet)
    block.next.previous = tuple(v.detach().clone() for v in now)
    return float(0.0) if X.numel() == 0 else (x - X).abs().amax()


class Publication:
    """Stores just what changes when new evidence arrives.
    The address query must receive the right VINTAGE of every prior point.
    """

    def __init__(
        self,
        model,
        tape,
        h,
        step,
        store,
        seed,
        fast=True,
        excluded=False,
        rows=2048,
        cells=12,
        revise=True,
        observer=None,
    ):
        n, t = step.shape[:2]
        assert t % 64 == 0 and t >= 64
        self.model = model
        self.tape = tape
        self.h = self.next = h
        self.reference = step
        self.store = store
        self.live = working(store)
        self.seed = seed
        self.fast, self.excluded, self.rows, self.cells = fast, excluded, rows, cells
        self.frag = None
        self.blocks = []
        self.revise = revise
        self.shifts = []
        self.banks = []
        self.ordered = []
        self.observer = observer
        self.impl = M.PlaceStore.candidates
        self.first = store.t

    def capture(self, m, args, pc):
        if self.frag is None:
            assert self.reference.shape[:2] == pc.p.shape[:2]
            self.frag = pc.p

    def start(self):
        lo = 64 * len(self.blocks)
        sl = slice(lo, lo + 64)
        part = {k: x[:, lo : sl.stop + PRE] for k, x in self.tape.items()}
        assert self.frag is not None
        with torch.autocast(self.reference.device.type, enabled=False):
            b = S.Segment(
                self.model,
                part,
                self.next,
                self.reference[:, sl],
                self.live,
                self.seed + lo,
                self.fast,
                self.excluded,
                self.rows,
                self.cells,
            )
            b.frag = self.frag[:, sl]
            b.keys(b.frag)
        self.blocks.append(b)
        return b

    def hear(self, mod, args, y):
        assert len(y) == 2 * len(self.reference)  # packed roots
        b = self.start() if args[-1] == 0 else self.blocks[-1]
        result = b.hear(mod, args, y)
        if args[-1] == 2:
            with torch.no_grad(), torch.autocast(y.device.type, enabled=False):
                self.complete(b)
        return result

    @torch.no_grad()
    def complete(self, b):
        frames = b.positions({})
        self.ordered.append(frames)
        at = self.live.t
        lo = at - self.first + PRE
        rows = slice(at, at + 64)
        for name, target in [("world", "world"), ("episode", "life")]:
            copy_to = getattr(self.live, target)
            copy_to[:, rows] = torch.as_tensor(self.tape[name][:, lo : lo + 64], device=copy_to.device)
        file(self.live, rows, frames["filing"])
        self.live.look[:, rows] = b.frag.detach().to(self.live.look.dtype)
        b.save()
        if self.observer is not None:
            self.observer(b, self.live)
        if self.revise:
            # Save just the prefix of the active span whose placement can be
            # different in a later window. Values, keys and all other fields are shared.
            bank = slice(max(self.store.first_observation, at - 64), at + 64)
            self.banks.append(
                (bank, tuple(getattr(self.live, k)[:, bank].clone() for k in ("point", "eye", "ahead")))
            )
            self.shifts.append(settle(self.live, self.next, frames, b))
        self.next = b.next
        self.live.t += 64

    def positions(self, t):
        assert len(self.blocks) * 64 == self.reference.shape[1]
        self.post = torch.cat([b.post for b in self.blocks], 1)
        self.p = torch.cat([b.p for b in self.blocks], 1)
        self.before = torch.cat([b.before for b in self.blocks], 1)
        self.sigma = torch.cat([b.sigma for b in self.blocks], 1)
        self.recorded = [b.recorded[0] for b in self.blocks]
        self.samples = self.blocks[-1].samples
        pos = torch.cat([self.h.ring, *[f["position"][:, PRE:] for f in self.ordered]], 1)
        raw = torch.cat([f["filing"] for f in self.ordered], 1)
        return dict(t, position=pos, filing=raw)

    def supervision(self):
        costs = tuple(zip(*(b.supervision() for b in self.blocks)))
        return tuple(torch.stack(t).mean() for t in costs)

    @torch.no_grad()
    def candidates(self, *packed):
        # Recompute addresses by time slice, never with a later version of the map.
        n, total = self.reference.shape[:2]
        length = total + PRE
        if not self.revise or total == 64:
            return self.impl(self.store, *packed)
        current = copy.copy(self.store)
        for k in ("point", "eye", "ahead"):
            setattr(current, k, getattr(self.store, k).clone())
        count = 0
        hits = []
        for i, (span, states) in enumerate(self.banks):
            lo = 0 if i == 0 else PRE + i * 64
            stop = PRE + (i + 1) * 64
            # All locations through this span are from its original time. Next block
            # reuses older stable estimates, revises the right trailing 64 rows.
            for field, v in zip(("point", "eye", "ahead"), states):
                getattr(current, field)[:, span] = v
            args = [
                u.reshape(n, length, *u.shape[1:])[:, lo:stop].flatten(0, 1).contiguous() for u in packed[:-1]
            ]
            end = self.first + (i + 1) * 64
            a, w, s, p = self.impl(current, *args, end)
            s = s.view(n, stop - lo, -1, 2)
            s[..., 0] += count
            count += len(a)
            hits.append((a, w.view(n, -1), s, p))
            if i + 1 < len(self.banks):
                # The earliest half of this version is never changed again,
                # so its final placement is the one used by later spans.
                for field in ("point", "eye", "ahead"):
                    sl = slice(span.start, max(span.start, span.stop - 64))
                    getattr(current, field)[:, sl] = getattr(self.live, field)[:, sl]
        a, w, s, p = zip(*hits)
        return torch.cat(a), torch.cat(w, 1).flatten(), torch.cat(s, 1).reshape(-1, 2), torch.cat(p)

    @torch.no_grad()
    def save(self):
        r = slice(max(self.store.first_observation, self.first - 64), self.live.t)
        for k in ("point", "eye", "ahead", "camera_var"):
            getattr(self.store, k)[:, r] = getattr(self.live, k)[:, r]

    @contextlib.contextmanager
    def active(self):
        with patch.object(self.store, "candidates", self.candidates):
            a = self.model.perception.register_forward_hook(self.capture)
            b = self.model.belief.recollection.register_forward_hook(self.hear)
            try:
                yield
            finally:
                a.remove()
                b.remove()
