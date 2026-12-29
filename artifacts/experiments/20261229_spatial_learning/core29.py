"""Use AP1.6 itself. Same targets, context, masks and heads. One shared belief pass with the perception frozen."""

from __future__ import annotations
import math, sys, os, json, inspect
from dataclasses import dataclass, asdict
from contextlib import contextmanager, nullcontext
from unittest.mock import patch
from functools import lru_cache
from pathlib import Path
from base29 import torch, np, M, SP, TR, GPU, W, CK, SHA, record, world, HERE, RUN, sha, D, replacement
from torch.nn import functional as F
import belief29 as B, spatial29 as R, optics
import frame29

assert Path(optics.__file__).parent == HERE.parent / "20261228_sensed_place"
P = 8
DEV = torch.device("cuda" if GPU else "cpu")
RECORDS = RUN / "sensor"


def config_tables():
    values = json.loads((HERE / "stats.json").read_text())
    assert values["sources"]["observer"] == sha(HERE / "observation29.py")
    return values


@lru_cache(maxsize=12)
def load(g, mode, seed):
    assert g in (2, 3, 4, 5) or 10 <= g <= 20 or 130 <= g <= 141
    src = torch.load(
        RECORDS / f"evidence-{g}-{mode}-{seed}.pt", weights_only=True, map_location="cpu", mmap=True
    )
    assert src["source"] == config_tables()["sources"]
    return src["data"]


def block(records, dev=DEV, eyes=None, total=1001):
    # No memory or access to any previous world. Local sensor interface and private teacher.
    d = []
    visits = []
    host = []
    visits = [(g, j, mode, seed) for g, j, mode, seed in records]
    for g, j, mode, seed in visits:
        x = record(g, j)
        field = {k: v[j, :total] for k, v in load(g, mode, seed).items()}
        truth = optics.integrate(SP.motion(x["position"][:, :total]).double()).float()[0]
        host.append(truth)
        pos = optics.pack(field["pose"], SP.point(x["position"][0, :total])[..., 3], field["step"])
        x["position"][0, :total] = pos
        x["felt"][0, :total, :3] = field["step"]
        d.append((x, field))
    obs = {k: torch.stack([s[k] for x, s in d]).to(dev) for k in d[0][1]}
    data = {}
    for k in d[0][0]:
        a = torch.cat([x[k][:, :total] for x, s in d])
        if k == "fixation" and eyes is not None:
            a = eyes.cpu()[:, :total]
        fill = dict(world=-1, prev_action=-1, fixation=1).get(k, 0)
        data[k] = torch.cat([torch.full_like(a[:, :P], fill), a], 1).to(dev)
    assert torch.equal(SP.motion(data["position"][:, P:]), obs["step"])
    assert torch.equal(data["felt"][:, P:, :3], obs["step"])
    return data, obs, torch.stack(host).to(dev)


def section(data, a, b):
    return {k: v[:, a:b] for k, v in data.items()}


@dataclass(frozen=True)
class Arm:
    name: str
    mode: str = "active"
    visual: bool = True
    teach: bool = True
    border: float = 0.0
    power: float | str = 1.0
    scale: float = 0.01
    lr: float = 0.001
    base_rate: float = 1e-5
    seed: int = 1381


def zeros(batch, length, net, device):
    st = net.denoiser.place.store(batch, length + P, device, blank=P)
    x = net.belief.initial(batch, device)
    cache = torch.zeros(batch, P + 1, net.belief.memory_out.in_features, device=device)
    return (st, x, cache, net.record.zero(batch, device), B.initial(batch, device, P))


def constants(seed, device=DEV):
    net, cfg, ck = world(device)
    torch.manual_seed(seed)
    return net, cfg, ck


def trainable(arm, device=DEV):
    model, cfg, ck = constants(arm.seed, device)
    assert cfg["data"]["context_prefix"] == P
    model.belief.requires_grad_(True).train()
    model.denoiser.checkpoint = bool(GPU)
    # Recompute activations only in the training pass. Dropout is absent.
    model.denoiser.train(bool(GPU))
    model.denoiser.place.fields.watching = False
    # Frozen shared keys need no per-asker gradient accounting. Their ordinary global observer tries to register a gradient on frozen leaves.
    model.denoiser.place.fields.asked_by = lambda who: nullcontext()
    model.harmoniser.eval()
    head = frame29.Estimate(arm.mode, arm.power).to(device)
    opt = torch.optim.AdamW(model.param_groups(), lr=cfg["optimizer"]["lr"])
    opt.load_state_dict(ck["opt"])
    for g in opt.param_groups:
        for p in g["params"]:
            if not p.requires_grad:
                opt.state.pop(p, None)
        g["params"] = [p for p in g["params"] if p.requires_grad]
        g["lr"] = arm.base_rate
    opt.add_param_group(dict(params=list(head.parameters()), lr=arm.lr, weight_decay=0.001))
    for group in opt.param_groups:
        for p in group["params"]:
            if p in opt.state:
                assert opt.state[p]["exp_avg"].shape == p.shape
    assert all(p.requires_grad == k.startswith("belief.") for k, p in model.named_parameters())
    return model, cfg, head, opt


def one_pass():
    return replacement(
        TR.p1_losses,
        [
            (
                "_, b_pred, nxt, new_carry, state = believe(Pc)",
                "emb_d, b_pred, nxt, new_carry, state = believe(Pc)",
            ),
            (
                "emb_d, b_pred_d, *_ = believe(Pc.replace(*(z.detach() for z in Pc.parts())))",
                "b_pred_d = b_pred",
            ),
        ],
    )


class Route:
    """Bridge to the frozen denoiser. All edits are private to the context."""

    def __init__(self, model, head, arm, carry, data, intervention="full", backend=None):
        self.model = model
        self.head = head
        self.arm = arm
        self.carry = carry
        self.data = data
        self.intervention = intervention
        self.update = None
        self.sense = head.encode(data, carry.path.shape[1])
        self.backend = backend
        self.heard = None
        self.test_hidden = None

    def hear(self, module, args, y):
        if args[-1] == 0 and self.intervention != "noinput":
            p = self.sense[-1].to(y.dtype)
            return torch.stack([y[:, ::2] + p, y[:, 1::2]], 2).flatten(1, 2)
        return y

    def state(self, module, args, response):
        hidden = response[0][:, ::2]
        self.heard = hidden
        if self.test_hidden is not None:
            hidden = self.test_hidden
        with torch.autocast(hidden.device.type, enabled=False):
            self.update = self.head.predict(
                self.carry, self.data, self.sense, hidden, deny=self.intervention == "deny"
            )
            shift, var = self.update.query()
            if self.intervention in ("weight", "off", "file"):
                shift = torch.zeros_like(shift)
            if self.intervention in ("move", "file"):
                var = None
            if not self.arm.visual:
                shift = shift.detach()
                if var is not None:
                    var = var.detach()
            self.shift, self.var = shift, var

    def select(self, store, lane, row, pos, world, life, stop):
        assert self.update is not None
        if self.intervention == "off":
            world = torch.full_like(world, -1)
        border = 0.0 if self.intervention in ("file", "off") else self.arm.border
        self.dispatch = self.route(self.shift, self.var, border)
        return self.dispatch.project(store, lane, row, pos, world, life, stop)

    @contextmanager
    def use(self):
        if self.backend is None and GPU:
            import fast29

            self.backend = fast29
        self.route = R.Dispatch if self.backend is None else self.backend.Dispatch
        function = R.read if self.backend is None else self.backend.read

        def call(st, *args):
            return self.select(st, *args)

        anchor = self.model.belief.recollection.register_forward_hook(self.hear)
        ask = self.model.belief.register_forward_hook(self.state)
        try:
            with (
                patch.object(M.PlaceStore, "candidates", call),
                patch.object(M.AS.Recall, "apply", staticmethod(function)),
            ):
                yield self
        finally:
            ask.remove()
            anchor.remove()


def detached(after, missing):
    return (
        *[M.Mamba3Carry(*(getattr(c, k).detach() for k in ("angle", "ssm", "k", "v"))) for c in after[:-1]],
        missing,
    )


def settle(net, c, memo, cache):
    with torch.no_grad(), TR.autocast(cache.device, net.cfg):
        if memo.t > P:
            s = net.outcome.surprise(cache[:, -1], c["reward"][:, P], c["terminated"][:, P])
            net.denoiser.place.settle(memo, c, P, s)


class Engine:
    def __init__(self, arm):
        self.arm = arm
        self.net, self.cfg, self.head, self.opt = trainable(arm)
        self.loss = one_pass()

    def forward(
        self,
        context,
        data,
        start,
        length,
        update,
        boot,
        intervention="full",
        backward=True,
        divisor=1,
        tap=None,
    ):
        net, cfg, head = self.net, self.cfg, self.head
        mem, hold, cache, record_, spatial = context
        assert mem.t == start + P and spatial.path.shape[1] == start
        end = start + length
        c = section(data[0], start, end + P)
        old = section(data[1], start, end)
        settle(net, c, mem, cache)
        scope = Route(net, head, self.arm, spatial, old, intervention)
        with scope.use():
            terms, after, current, rec = self.loss(
                net, c, hold, cache, cfg, boot, 15625 + update, record_, mem
            )
            # The frozen auxiliary heads for movement, noise and range have no trainable gradient path to Mamba.
            total = net.harmoniser(TR.groups(terms))
            if self.arm.teach or tap is not None:
                geo, disp, target, var, valid = B.movement(
                    scope.update, data[1]["pose"][:, :end], data[2][:, :end]
                )
                terms["space"] = geo
                if self.arm.teach:
                    total = total + self.arm.scale * geo
            if tap is not None:
                tap(scope, terms, total)
            if backward:
                (total / divisor).backward()
            logs = {k: v.detach() for k, v in terms.items()}
            logs.update(
                change=scope.update.z.detach().abs().mean(),
                scale=scope.update.risk.detach().mean(),
                size=scope.update.h.detach().abs().mean(),
                field=scope.shift.detach().abs().mean(),
                lrms=scope.sense[-1].detach().square().mean().sqrt(),
            )
        mem.t += length
        carry = detached(after, hold[-1])
        return (mem, carry, current.detach(), rec.detach(), scope.update.after()), logs

    def step(self):
        world_norm = torch.nn.utils.clip_grad_norm_(self.net.belief.parameters(), 1.0)
        head_norm = torch.nn.utils.clip_grad_norm_(self.head.parameters(), 1.0)
        self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        return world_norm, head_norm
