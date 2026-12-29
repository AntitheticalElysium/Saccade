"""A small causal integration reference for the staged AP1.6. No action labels.
The local optical learner and the three reads are active together. This is not
a replacement of the production trainer or its acquisition/release code.
"""

from contextlib import contextmanager
from dataclasses import dataclass
from unittest.mock import patch

import torch
from torch import nn
import torch.nn.functional as F

import optics as O
from data_view import retina
from reference import B, M, TR
from joint_view import Pair
from view_model import objective
from variants import replacement

P = 8


@dataclass
class Frame:
    posterior: torch.Tensor
    tape: torch.Tensor
    previous: torch.Tensor
    prior_steps: torch.Tensor
    steps: torch.Tensor
    depth: torch.Tensor
    local_loss: torch.Tensor
    memory: object
    first: torch.Tensor
    seed: int


class Where(nn.Module):
    """One additional spatial question each time a Mamba layer already asks.
    The three questions condition on the belief at that layer. They share its
    existing surface key. There is no second recurrent network or private map.
    """

    def __init__(self, W):
        super().__init__()
        self.decide = nn.ModuleList(nn.Linear(W + 4, 3) for _ in range(3))
        self.update = nn.ModuleList(nn.Linear(6, W, bias=False) for _ in range(3))
        self.span = nn.Parameter(torch.full((3,), -1.0))
        self.focus = nn.Parameter(torch.full((3,), 2.0))
        for layer in self.decide:
            nn.init.normal_(layer.weight, std=0.003)
            nn.init.zeros_(layer.bias)
        for layer in self.update:
            nn.init.normal_(layer.weight, std=0.002)

    def align(self, fields, r, x, obs, store, global_id, seed, mask):
        # Compare a small set of visible surfaces to the *same* filed keys.
        # No current-world model output is in this history.
        b, t, n = obs.shape[:3]
        limit = store.t
        device = obs.device
        rng = torch.Generator(device=device).manual_seed(seed)
        take = torch.randperm(n, device=device, generator=rng)[:12]
        listed = torch.randperm(max(limit - P, 1) * n, device=device, generator=rng)[:512]
        if limit == P:
            return x, x.new_zeros(b, t, 4)
        row = P + listed // n
        cell = listed % n
        seen = obs[:, :, take]
        old = store.look[:, row, cell].float()
        k = fields.part("look", old)
        q = fields.part("look", seen.float())
        anchor = store.point[:, row, cell, :3].float()
        eligible = global_id[..., None] == store.world[:, row][:, None, :]
        if mask:
            eligible = torch.zeros_like(eligible)
        depth = self.frame.depth[:, :, take]
        rel = O.rays(9, device).flatten(1).T[take] * depth[..., None]
        arm = O.rot(rel[..., :2], x[..., None, 2])
        local = torch.cat([arm + x[..., None, :2], rel[..., 2:]], -1)
        delta = anchor[:, None, None] - local[..., None, :]
        sim = (q.flatten(1, 2) @ k.mT).reshape(*rel.shape[:-1], len(row)) * 0.5
        variance = self.span[r].exp().square() * (1 + depth.square() * 0.04)
        logits = sim * self.focus[r].exp() - delta.square().sum(-1) / (2 * variance[..., None])
        logits = logits.masked_fill(~eligible[:, :, None], -torch.inf)
        w = F.pad(logits, (0, 1)).softmax(-1)[..., :-1]
        # Information about translation and yaw in a linearization around x.
        # Null answers carry zero information. Depth uncertainty grows with range.
        weights = w.sum(-1) / variance
        rotation = torch.stack([-arm[..., 1], arm[..., 0]], -1)
        identity = torch.eye(2, device=device).expand(b, t, len(take), -1, -1)
        J = torch.cat([identity, rotation[..., None]], -1)
        rhs = (w[..., None] * delta[..., :2]).sum(-2) / variance[..., None]
        h = (J.mT @ J * weights[..., None, None]).sum(2)
        force = (J.mT @ rhs[..., None]).sum(2)
        mat = h + torch.eye(3, device=device)
        fit = torch.linalg.solve(mat, force).squeeze(-1)
        peak = w.amax(-1).mean(-1)
        mass = w.sum(-1).mean(-1)
        likeness = (w * sim).sum(-1).mean(-1)
        evidence = torch.stack([mass, peak, likeness, fit.norm(dim=-1)], -1)
        return x + fit, evidence

    def forward(self, p, r, fields, key, world, mask=False):
        f = self.frame
        x0 = f.posterior
        u = f.steps
        b, t = p.shape[:2]
        if r == 0:
            self.current = O.integrate(u, x0)
        # Each round recomputes the alignment at the previous estimate.
        # Advance again from *the same* incoming state, no triple counting.
        estimate, evidence = self.align(fields, r, self.current.detach(), key, f.memory, world, f.seed, mask)
        dec = self.decide[r](torch.cat([F.layer_norm(p.float(), (p.shape[-1],)), evidence], -1)).float()
        mass = evidence[..., 0, None]
        gate = mass * torch.sigmoid(dec[..., :1] - 3.0)
        uncertainty = F.softplus(dec[..., 1:] - 2.0) + 0.001
        # Literal causal baseline. One world per test lane, terminate at resets.
        current = x0
        pose = []
        for j in range(t):
            propagated = O.compose(current, u[:, j])
            residual = estimate[:, j] - propagated
            correction = torch.cat(
                [residual[:, :2], torch.atan2(residual[:, 2:].sin(), residual[:, 2:].cos())], -1
            )
            current = propagated + gate[:, j] * correction
            current = torch.where(f.first[:, j, None], torch.zeros_like(current), current)
            pose.append(current)
        self.current = torch.stack(pose, 1)
        previous = torch.cat([x0[:, None], self.current[:, :-1]], 1)
        raw = O.compose(previous, u)
        shift = self.current - raw
        reply = torch.cat(
            [O.rot(shift[..., :2], -raw[..., 2]), shift[..., 2:], gate, uncertainty.log() * mass], -1
        )
        self.tape.append((self.current, gate, uncertainty, evidence))
        return self.update[r](reply).to(p.dtype)


class Sensor(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.local = Pair("residual")
        self.where = Where(cfg["belief"]["width"])

    def blank(self, n, device):
        return (torch.zeros(n, 3, device=device), torch.zeros(n, P, M.SP.SIZE, device=device))

    def observe(self, c, old, store, seed, step=None):
        # c has no position. No extra RGB or depth channel, and no expert data.
        assert "position" not in c and c["frames"].shape[-1] == 3
        x = retina(c["frames"][:, P - 1 :]).float() / 255
        order = c["prev_action"].unfold(1, P, 1)[:, 1:]
        # A new maze may begin anywhere in the eight command slots.
        ids = c["world"].unfold(1, P, 1)[:, 1:]
        cmd = order.masked_fill(ids != ids[..., -1:], -1).flatten(0, 1)
        b, t = x.shape[:2]
        left = x[:, :-1].flatten(0, 1)
        right = x[:, 1:].flatten(0, 1)
        prior = self.local.prior(cmd)
        posterior = self.local.after(left, right, cmd, prior)
        if step is not None:
            # Instrument branch available before the corresponding photograph.
            prior = posterior = step[:, P:].flatten(0, 1)
        z = self.local.distance(x.flatten(0, 1)).view(b, t, 27, 27)
        ranges = z.unfold(1, 2, 1).movedim(-1, 2).flatten(0, 2)
        views = torch.stack([left, right], 1)
        first = c["first"][:, P:]
        ok = c["valid"][:, P:] & c["valid"][:, P - 1 : -1] & ~first
        good = ok.flatten()
        if good.any():
            valid = good.repeat_interleave(2)

            def score(q):
                return objective(views[good], ranges[valid], q[good])[0]

            cost = score(posterior) if step is not None else 0.5 * (score(prior) + score(posterior))
        else:
            cost = z.sum() * 0.0

        def v(u):
            return torch.where(ok[..., None], u.reshape(b, t - 1, 3), 0.0).detach()

        return Frame(
            old[0],
            old[1],
            x[:, -1].detach(),
            v(prior),
            v(posterior),
            z[:, 1:, 1::3, 1::3].flatten(2).detach(),
            cost,
            store,
            first,
            seed,
        )


class Integrate:
    def __init__(self, m, c, old, store, seed=25, mask=False, step=None):
        self.m = m
        self.raw = c
        self.module = m.sensor.where
        self.frame = m.sensor.observe(c, old, store, seed, step)
        self.mask = mask
        self.results = []
        self.capture = None

    def after_sight(self, _, inputs, percept):
        if percept.p.shape[1] == self.frame.depth.shape[1] and self.capture is None:
            self.capture = percept.p.detach()

    def heard(self, _, args, y):
        p = y[:, ::2].float()
        k = args[-1]
        fields = self.m.denoiser.place.fields
        if k == 0:
            self.module.tape = []
        with torch.autocast(p.device.type, enabled=False):
            answer = self.module(p, k, fields, self.capture, self.raw["world"][:, P:], self.mask)
        if k == 2:
            self.results.append(self.module.tape)
        return torch.stack([p + answer, y[:, 1::2].float()], 2).flatten(1, 2).to(y.dtype)

    def positions(self, t):
        assert len(self.results) == 2 and self.capture is not None
        f = self.frame
        post = self.results[0][-1][0].detach()
        previous = torch.cat([f.posterior[:, None], post[:, :-1]], 1)
        minus = O.compose(previous, f.prior_steps)
        minus = torch.where(f.first[..., None], torch.zeros_like(minus), minus)
        self.before = minus
        self.after = post
        packed = O.pack(post, f.depth, f.steps, view=minus)
        file = O.pack(post, f.depth, f.steps)
        self.packed = torch.cat([f.tape, packed], 1)
        self.next = (post[:, -1].clone(), self.packed[:, -P:].clone())
        return dict(t, position=self.packed, filing=file)

    @contextmanager
    def apply(self):
        self.module.frame = self.frame
        a = self.m.perception.register_forward_hook(self.after_sight)
        b = self.m.belief.recollection.register_forward_hook(self.heard)
        try:
            yield
        finally:
            a.remove()
            b.remove()
            del self.module.frame

    def input(self):
        feeling = self.raw["felt"].clone()
        feeling[:, P:, :3] = self.frame.steps
        # This is used by the belief after the observation. The position
        # used by G1 will be computed from the earlier information only.
        return dict(self.raw, felt=feeling)


def construct():
    cfg = B.configuration()
    cfg["data"]["channels"] = 3
    assert cfg["memory"]["asking"]["mamba"]["layers"] == [3, 4, 5]
    m = M.M0(cfg)
    m.sensor = Sensor(cfg)
    return m, cfg


@contextmanager
def training():
    # The tested training path for one 64-or-shorter microbatch. The actual
    # world and all original forecast heads are unmodified.
    a = "        x0 = tuple(torch.cat([a, b.detach()], 1) for a, b in zip(Pp.parts(), Pc.parts()))"
    loss = replacement(TR.p1_losses, [(a, "        t = model._spatial.positions(t)\n" + a)])
    run = replacement(
        M.PlaceMemory.run, [("P, pos[:, prefix:], world[:, prefix:]", 'P, c["filing"], world[:, prefix:]')]
    )
    with patch.object(TR, "p1_losses", loss), patch.object(M.PlaceMemory, "run", run):
        yield


def compute(m, c, cfg, store, carry, cache, record, pose, mask=False, instrument=None, seed=25):
    trace = Integrate(m, c, pose, store, seed=seed, mask=mask, step=instrument)
    m._spatial = trace
    with trace.apply():
        terms, new, now, rst = TR.p1_losses(
            m, trace.input(), carry, cache, cfg, [False] * len(cache), 0, record, store
        )
    del m._spatial
    return terms, new, now, rst, trace
