"""A bounded session for a real segment. The exact view is not available here.
A symbol for the relative step is independent of either the position or the depth file.
"""

from dataclasses import dataclass
from unittest.mock import patch
from contextlib import contextmanager

import torch
import numpy as np

from local import C, M, TR, Camera, O, PRE, root, count, chunk_map  # noqa: F401
import runtime


@dataclass
class History:
    center: torch.Tensor
    covariance: torch.Tensor
    measured: torch.Tensor
    ring: torch.Tensor
    previous: tuple | None = None


def initial(n, device):
    position, covariance = root(n, device)
    return History(position, covariance, position.clone(), torch.zeros(n, PRE, M.SP.SIZE, device=device))


def instrument(chunk, dev, noise=0.0, seed=21):
    tape = chunk_map(chunk)
    assert "position" not in tape
    step = tape["felt"][:, PRE:, :3].copy()
    # Simulated instrument. The body state and the sensory teacher are distinct.
    assert np.all(step[tape["first"][:, PRE:]] == 0.0)
    felt = tape["felt"].copy()
    if np.any(np.asarray(noise) > 0.0):
        levels = np.broadcast_to(np.asarray(noise, dtype=np.float64), (len(step),))[:, None]
        rng = np.random.default_rng(seed)
        increments = step[..., :2]
        speed = np.linalg.norm(increments, axis=-1)
        parts = (speed.cumsum(1) // 20).astype(int)
        slip = np.take_along_axis(rng.normal(size=(len(step), int(parts.max()) + 1)), parts, 1)
        felt[:, PRE:, :2] += levels[..., None] * (
            increments * slip[..., None] + speed[..., None] * rng.standard_normal(increments.shape)
        )
        felt[:, PRE:, 2] += np.deg2rad(levels * 100) * np.sqrt(speed / 100) * rng.standard_normal(speed.shape)
    return dict(tape, felt=felt), torch.as_tensor(step, device=dev)


def prepare(m, c, camera, store, old, step, rows, cells, seed, excluded):
    device = step.device
    n, t = step.shape[:2]
    random = torch.Generator(device=device).manual_seed(seed)

    def idx(z):
        return torch.as_tensor(c[z], device=device)

    frames = idx("frames")
    initial = idx("first")
    session = idx("world")[:, PRE:]
    first = initial[:, PRE:]
    valid = idx("valid")
    u = idx("felt")[:, PRE:, :3].float()
    anchor, counted = old.center, old.measured
    truth = count(counted, step, first)
    depth, cost = camera.observe(frames, initial, valid, step)
    # There is no access to the future part of the allocated array.
    limit = store.t
    pad = getattr(store, "first_observation", PRE)
    loaded = max(1, limit - pad)
    slot = torch.randint(81, (n, rows), device=device, generator=random)
    h = torch.randint(loaded, (n, rows), device=device, generator=random)
    h += pad if limit > pad else 0
    lane = torch.arange(n, device=device)[:, None]
    made = store.world[lane, h]
    matches = (session[:, :1] == made) & (made >= 0)
    if excluded or limit <= pad:
        matches = torch.zeros_like(matches)
    v = store.point[lane, h, slot].float()
    matches = matches & (v[..., 3] > 0) & (v[..., 3] < 25.0)
    center = anchor[:, None, :2]
    point = torch.cat([v[..., :2] - center, v[..., 2:3]], -1)
    vv = store.camera_var[lane, h].clamp(min=1.0e-10)
    a = torch.stack([(limit - h).float().log(), 0.5 * vv.log()], -1)
    count_old = (store.world[:, :limit] == session[:, :1]).sum(-1)
    bulk = (count_old.float() * 81 / rows).clamp(min=1.0).log()
    look = store.look[lane, h, slot]
    # The same rays are used in all three rounds.
    legit = depth < 25.0
    chosen = (torch.rand((n, t, 81), generator=random, device=device) + legit).topk(cells, -1).indices
    good = legit.gather(-1, chosen) & (first.cumsum(1) == 0)[..., None]
    local = O.rays(9, device).flatten(1).T[chosen] * depth.gather(2, chosen)[..., None]
    item = (look, point, a, matches, bulk, chosen, good, local)
    return u, first, truth, depth, cost, item


class Segment:
    """The instrument and the stored view live at distinct times.
    A segment is a single publication interval. Use more than one for 256.
    """

    def __init__(self, model, tape, h, step, store, seed, fast=False, excluded=False, rows=2048, cells=12):
        self.model = model
        self.h = h
        self.store = store
        self.fast = fast
        self.read = model.sensor
        self.n = len(h.center)
        self.u, self.first, self.truth, self.d, self.image, self.samples = prepare(
            model, tape, model.sensor, store, h, step, rows, cells, seed, excluded
        )
        self.a = torch.cat([torch.zeros_like(h.center[:, :2]), h.center[:, 2:]], -1)
        self.reference = self.truth.clone()
        self.reference[..., :2] -= h.center[:, None, :2] * (self.first.cumsum(1) == 0)[..., None]
        self.recorded = []
        self.frag = None

    def convert(self, q):
        return torch.cat(
            [q[..., :2] + self.h.center[:, None, :2] * (self.first.cumsum(1) == 0)[..., None], q[..., 2:]], -1
        )

    def keys(self, codes):
        z, m, a, mask, bulk, chosen, good, local = self.samples
        f = self.model.denoiser.place.fields
        seen = codes.gather(-2, chosen[..., None].expand(*chosen.shape, codes.shape[-1])).detach()
        with torch.autocast(seen.device.type, enabled=False), f.asked_by("mamba"):
            self.locale = local, f.part("look", seen.float()), good
            self.past = m, f.part("look", z.float()), a, mask, bulk

    def capture(self, mod, args, pc):
        if self.frag is None and pc.p.shape[1] == self.u.shape[1]:
            self.frag = pc.p
            self.keys(pc.p)

    def hear(self, module, args, y):
        # The two gradient roots must remain separate where their hidden
        # features carry a different path into the input encoders.
        k = args[-1]
        all_here = len(y) == self.n * 2
        assert self.frag is not None

        def two(x):
            return torch.cat([x, x]) if all_here else x

        with torch.autocast(y.device.type, enabled=False):
            a, P, u, first = map(two, (self.a, self.h.covariance, self.u, self.first))
            if k == 0:
                self.state = self.read.zero_proof(a, P, u, first, self.fast)
                self.work = []
            answer, self.state, note = self.read.update(
                k,
                y[:, ::2].float(),
                a,
                P,
                u,
                first,
                self.state,
                tuple(map(two, self.locale)),
                tuple(map(two, self.past)),
                self.fast,
            )
            current = tuple(v[: self.n] for v in (*self.state, *note))
            self.work.append(current)
            if k == 2:
                self.recorded.append(self.work)
            return (
                torch.stack((y[:, ::2].float() + answer, y[:, 1::2].float()), dim=2).flatten(1, 2).to(y.dtype)
            )

    def positions(self, t):
        self.x, self.p, self.mu, self.sigma, self.gate, self.extra = self.recorded[0][-1]
        self.post = self.convert(self.x.detach())
        self.before = self.convert(self.mu.detach())
        written = O.pack(self.post, self.d, self.u)
        # Only older rows of the point component are read at any target.
        asked = O.pack(self.post, self.d, self.u, view=self.before)
        frames = torch.cat((self.h.ring, asked), 1)
        self.next = History(
            self.post[:, -1].clone(),
            self.p[:, -1].detach().clone(),
            self.truth[:, -1].clone(),
            frames[:, -PRE:].clone(),
        )
        return dict(t, position=frames, filing=written)

    def supervision(self):
        valid = ~self.first
        v = self.reference
        terms = []
        for x, P, y, Q, *_ in self.recorded[0]:
            loss = C.miss(x, P, v) + C.miss(y, Q, v)
            terms.append((loss * valid).sum() / valid.sum().clamp(min=1))
        return torch.stack(terms).mean(), self.image

    @contextmanager
    def active(self):
        grab = self.model.perception.register_forward_hook(self.capture)
        ask = self.model.belief.recollection.register_forward_hook(self.hear)
        try:
            yield
        finally:
            grab.remove()
            ask.remove()

    @torch.no_grad()
    def save(self):
        place = self.store
        var = self.p.diagonal(dim1=-2, dim2=-1)[..., :2].mean(-1)
        place.camera_var[:, place.t : place.t + self.u.shape[1]] = var


def loss_function(use_pair, record):
    source = runtime.REFERENCE
    import inspect

    edits = []
    env = {}
    if use_pair:
        import speedups

        src = inspect.getsource(source)
        a, b = src.index("        def believe(percept):"), src.index("        x0 = tuple(")
        updated = """        b_pred,nxt,new_carry,state,emb_d,b_pred_d=paired(model,Pc,t,P,rst,seq,fresh,carry,cache)
        new_cache=torch.cat([b_pred[:, -P:],nxt[:, -1:]],1).detach().float()
"""
        edits.append((src[a:b], updated))
        env["paired"] = speedups.paired
    if record:
        edits.append(
            (
                "memory, hid = (model.belief.memory(b_pred), rin), []",
                "memory, hid = (model.belief.memory(b_pred), model.denoiser.record_read(rin)), []",
            )
        )
    a = "        x0 = tuple(torch.cat([a, b.detach()], 1) for a, b in zip(Pp.parts(), Pc.parts()))"
    edits.append((a, "        t = model.current_segment.positions(t)\n" + a))
    return runtime.variants.replacement(source, edits, **env)


@contextmanager
def routed(paired=True, record=True):
    call = loss_function(paired, record)
    body = runtime.variants.replacement(
        M.PlaceMemory.run, [("P, pos[:, prefix:], world[:, prefix:]", 'P, c["filing"], world[:, prefix:]')]
    )
    with patch.object(TR, "p1_losses", call), patch.object(M.PlaceMemory, "run", body):
        yield
