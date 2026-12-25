"""A common write code, three separate queries and a causal, world-local store. Experiment only."""

from pathlib import Path
from types import SimpleNamespace as NS
import sys, math, copy
import json as json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint as checkpoint
from saccade import model as M, train as T, gaze_rollout as GR  # noqa: F401 - rollout shared with live.py
from saccade.eval import ap1 as AP

ROOT = Path(__file__).resolve().parent
P = ROOT.parent
RUN = ROOT / "run"
CK = P.parent / "saccade_ap1/p1_world1/ckpt_10.pt"
sys.path[:0] = [str(P / "20261218_memory_in_belief"), str(P / "20261219_phase4")]
import memory_model as MM
from memory_model import R as R, RH
import layout
import encode as encode
from importlib import import_module

gpu_check = import_module("artifacts.experiments.20261219_phase4.fresh").gpu_check

layout.RUN = RUN
DEV = torch.device("cuda")
S, L, H, D = 32, 512, 4, 32
SEED = 201231


def tensor(v):
    return torch.tensor(np.array(v), device=DEV)


def gen(s):
    return torch.Generator(device=DEV).manual_seed(int(s))


def timing(x):
    freq = torch.exp(torch.arange(16, device=x.device) * (-math.log(2048) / 15)) * math.pi
    a = x.float()[..., None] * freq
    return torch.cat([a.sin(), a.cos()], -1)


def unit(z, d):
    return F.normalize(z.float(), dim=-1) * math.sqrt(d)


def fix_code(signal, step, k_max):
    if isinstance(signal, int) and signal == 7 and step == 2 and k_max == 8:
        step = 3
    return step * (k_max + 1) + signal


M.shortcut_code = fix_code


class Cue(nn.Module):
    def __init__(self):
        super().__init__()
        self.scene = nn.Linear(1304, H * D, bias=False)
        self.prior = nn.Linear(256, H * D, bias=False)
        self.cmd = nn.Embedding(17, H * D)

    def forward(self, p, a, b):
        # All three components exist before seeing the target. No action after that target can enter.
        parts = [self.scene(p), self.prior(b), self.cmd(a.clamp_min(0))]
        y = sum(F.normalize(z.float().unflatten(-1, (H, D)), dim=-1) for z in parts)
        return unit(y, D) * (a >= 0)[..., None, None]


class Family(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.arm = arm
        self.write = Cue()
        self.ask = nn.ModuleDict({k: Cue() for k in ("belief", "eye", "physical")})
        for name, reader in self.ask.items():
            if arm in ("copy", "absent"):
                reader.load_state_dict(self.write.state_dict())
            else:
                # Source and request have equal row norms even in the independent control.
                for u, v in zip(reader.parameters(), self.write.parameters()):
                    u.data.copy_(F.normalize(u.data, dim=1) * v.detach().norm(dim=1, keepdim=True))
        for w in self.write.parameters():
            assert all(w.data_ptr() != v.data_ptr() for v in self.ask.parameters())

    def score(self, name, source, request, detach=False):
        k = self.write(*source)
        if detach:
            k = k.detach()
        q = self.ask[name](*request)
        sim = torch.einsum("bthd,bjhd->btjh", q, k).float() / math.sqrt(D)
        return sim if self.arm != "absent" else sim * 0


# A transition is indexed by the arrival time. Terminal observations remain available across a real reset.
class GlobalRead(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.name = kind
        self.d = 16 if kind == "eye" else 32
        self.dv = 16 if kind == "eye" else 64
        self.q = nn.Sequential(
            nn.LayerNorm(48 if kind == "eye" else 512), nn.Linear(48 if kind == "eye" else 512, H * self.d)
        )
        self.k = nn.Linear(529, H * self.d)
        self.v = nn.Linear(MM.EVIDENCE, H * self.dv)
        self.clock = nn.Linear(32, H * self.d, bias=False)
        nn.init.zeros_(self.clock.weight)
        self.null = nn.Linear(H * self.d, 2)
        self.out = nn.Linear(H * self.dv, 48 if kind == "eye" else 256, bias=False)
        nn.init.zeros_(self.out.weight)

    def project(self, key, val):
        k = unit(self.k(key).unflatten(-1, (H, self.d)), self.d)
        return k, self.v(val).float().unflatten(-1, (H, self.dv))

    def answer(self, x, s):
        q = unit(self.q(x).unflatten(-1, (H, self.d)), self.d)
        z = torch.einsum("bthd,bjhd->btjh", q, s.k).float()
        # Relative time basis. Use the actual interval across lives too.
        clock = self.clock(timing(s.elapsed)).float().unflatten(-1, (H, self.d))
        z = (z + (q[:, :, None] * clock).sum(-1)) / self.d**0.5
        z = z + s.cue
        z = z.masked_fill(~s.mask[..., None], -torch.inf)
        empty = self.null(q.flatten(-2)).float()[:, :, None]
        soft = torch.cat([z[..., :2], empty], 2).softmax(2)[:, :, :-1]
        v = z[..., 2:]
        rem = F.softplus(v)
        stick = (F.logsigmoid(v) - rem.flip(2).cumsum(2).flip(2) + rem).exp()
        w = torch.cat([soft, stick], -1)
        if s.check:
            assert torch.isfinite(w).all() and not w[~s.mask].count_nonzero()
            assert w.sum(2).amax() < 1.001
        if s.observe:
            s.weights = w.detach()
        ans = torch.einsum("btjh,bjhv->bthv", w, s.v).flatten(-2)
        return self.out(ans).to(x.dtype)

    def forward(self, h, x0, s):
        a = self.answer(torch.cat([h[:, ::2], x0[:, ::2]], -1), s)
        return torch.stack([a, torch.zeros_like(a)], 2).flatten(1, 2)


class Gaze(nn.Module):
    def __init__(self, model, ck):
        super().__init__()
        self.ev = AP.Evaluation(ck, RUN / "unused", True, DEV).rollout(model)
        self.read = GlobalRead("eye")
        assert ck["fixation_controller"]["served_version"] == 3521
        self.ev.head.requires_grad_(False)
        self.register_buffer("scale", ck["fixation_controller"]["scale"].float())

    def forward(self, feat, ctx):
        e = self.ev
        with torch.autocast("cuda", enabled=False):
            h = e.head.stem((feat.half().float() - e.mean) / e.std)
            scene = (h * (h @ e.head.query / math.sqrt(48.0)).softmax(-1)[..., None]).sum(-2)
        mod = self.read.answer(scene[:, None], ctx)[:, 0]
        with torch.autocast("cuda", enabled=False):
            windows = h * (1 + mod[:, None].float())
            return e.head.head(torch.cat([windows, scene[:, None].expand_as(h)], -1))


def cut_fine(place):
    orig = place.inject

    def cut(i, x, r):
        w = torch.cat([r[:, :, :81], torch.zeros_like(r[:, :, 81:90]), r[:, :, 90:]], 2)
        return orig(i, x, w)

    place.inject = cut


class Agent:
    def __init__(self, arm, seed=SEED):
        torch.manual_seed(seed)
        ck = torch.load(CK, map_location="cpu", weights_only=False, mmap=True)
        cfg = copy.deepcopy(ck["cfg"])
        self.cfg = cfg
        self.m = m = M.M0(cfg).to(DEV)
        m.load_state_dict(ck["model"])
        m.perception.requires_grad_(False)
        m.denoiser.checkpoint = False
        self.eye = Gaze(m, ck).to(DEV)
        mem = m.denoiser.place
        mem.stores.requires_grad_(False)
        cut_fine(mem)
        o = cfg["optimizer"]
        self.opt = torch.optim.AdamW(m.param_groups(), lr=o["lr"], betas=tuple(o["betas"]), eps=o["eps"])
        self.opt.load_state_dict(ck["opt"])
        for group in self.opt.param_groups:
            group["lr"] = 1.0e-5 * group["lr_scale"]
        m.belief.read = GlobalRead("belief").to(DEV)
        self.family = Family(arm).to(DEV)
        self.arm = arm
        head = RH.build("no_belief", 1812)
        state = torch.load(
            P / "20261218_memory_in_belief/run/final_1800.pt", weights_only=False, map_location="cpu", mmap=True
        )
        head.load_state_dict(state["world_reader"])
        self.h = head
        self.opt.add_param_group(
            dict(
                params=[
                    *m.belief.read.parameters(),
                    *self.family.write.parameters(),
                    *self.family.ask.belief.parameters(),
                    *self.family.ask.physical.parameters(),
                ],
                lr=0.00015,
                weight_decay=0.01,
            )
        )
        self.opt.add_param_group(dict(params=list(head.parameters()), lr=0.00002, weight_decay=0.01))
        self.eopt = torch.optim.AdamW(
            [*self.eye.parameters(), *self.family.ask.eye.parameters()], lr=0.0002, weight_decay=0.05
        )
        self.disable = set()
        self.check = False

    def snapshot(self):
        return dict(
            weights=self.m.state_dict(),
            family=self.family.state_dict(),
            eye=self.eye.state_dict(),
            head=self.h.state_dict(),
            opt=self.opt.state_dict(),
            eopt=self.eopt.state_dict(),
            arm=self.arm,
        )

    def restore(self, state, optim=True):
        self.m.load_state_dict(state["weights"])
        self.family.load_state_dict(state["family"])
        self.h.load_state_dict(state["head"])
        self.eye.load_state_dict(state["eye"])
        if optim:
            self.opt.load_state_dict(state["opt"])
            self.eopt.load_state_dict(state["eopt"])


def batch_axes(rows, indices):
    return rows[:, None] if indices.ndim == 2 else rows


class Bank:
    def __init__(self, agent, worlds, length=L):
        self.agent = agent
        self.b = len(worlds)
        self.length = length
        self.rows = torch.arange(self.b, device=DEV)
        self.ws = worlds
        self.x = []
        rgb = []
        for w in worlds:
            z = layout.lane(w // 24, w % 24)
            d, k = layout.inventory(z)
            self.x.append(NS(n=z["n"], z=z, d=d, truth=k))
            rgb.append(np.load(RUN / f"rgb{w // 24}.npy", mmap_mode="r")[w % 24, :length])
        self.frames = tensor(np.stack(rgb))

        def field(k):
            return tensor(np.stack([x.z[k][:length] for x in self.x]))

        self.first = field("first")
        self.done = field("done")
        self.pos = field("position").long()
        self.life = field("life").long()
        self.act = field("act").long()
        self.cmd = field("prev").long()
        self.reward = field("reward").float()
        self.t = torch.arange(length, device=DEV).expand(self.b, -1)
        self.clock = self.t - tensor(np.stack([x.d["first"][:length] for x in self.x]))
        self.cond = torch.cat(
            [
                field("delta").float(),
                self.reward[..., None],
                self.done.float()[..., None],
                F.one_hot(self.cmd + 1, 18).float(),
            ],
            -1,
        )
        with torch.no_grad(), T.autocast(DEV, agent.cfg):
            per = [agent.m.perception.periphery(q) for q in self.frames.flatten(0, 1).split(384)]
            self.p, self.v = [torch.cat(y).float().unflatten(0, (self.b, length)) for y in zip(*per)]
        self.cond = torch.cat([self.v, self.cond], -1)
        self.previous = torch.cat([self.p.flatten(2), self.v], 2).roll(1, 1)
        self.previous[self.first] = 0.0

        def empty(*s):
            return torch.zeros((self.b, length, *s), device=DEV)

        self.g = empty(9, 64)
        self.fix = empty(2).long() + 1
        self.look = empty(81)
        self.bp = empty(256)
        self.post = empty(256)
        self.sensor = empty(256)
        self.val = empty(82, 4, 16).half()
        self.obs = empty(MM.OBS).bfloat16()
        self.carry = agent.m.belief.initial(self.b, DEV)
        self.next = torch.zeros(self.b, 256, device=DEV)
        self.record = agent.m.record.zero(self.b, DEV)
        self.filled = 0
        self.projections = {}
        self.code = empty(H, D)
        self.diagnostics = {}

    def fields(self, ix, t):
        return self.previous[ix, t], self.cmd[ix, t], self.bp[ix, t]

    def vectors(self, rows, ts):
        ix = batch_axes(rows, ts)
        prev = (ts - 1).clamp_min(0)
        act = F.one_hot(self.cmd[ix, ts].clamp_min(0), 17)
        a = self.sensor[ix, prev]
        b = self.sensor[ix, ts]
        key = torch.cat([a, b, act], -1).bfloat16()
        rew = MM.symlog(self.reward[ix, ts])
        val = torch.cat(
            [self.obs[ix, prev], self.obs[ix, ts], act.to(a.dtype), rew[..., None], self.done[ix, ts, None]], -1
        ).bfloat16()
        return key, val

    @torch.no_grad()
    def update(self, ts):
        k, v = self.vectors(self.rows, ts)
        for read in [self.agent.eye.read, self.agent.m.belief.read]:
            key, val = read.project(k, v)
            if read.name not in self.projections:
                self.projections[read.name] = [
                    torch.zeros(self.b, self.length, *q.shape[2:], device=DEV) for q in (key, val)
                ]
            for dst, src in zip(self.projections[read.name], [key, val]):
                dst[self.rows[:, None], ts] = src
        self.code[self.rows[:, None], ts] = self.agent.family.write(*self.fields(self.rows[:, None], ts))

    def context(self, read, rows, t, online=False, observe=False):
        # t is [B, S]. Cross-life rows can be read immediately at a reset.
        n = self.filled
        order = self.t[rows, :n]
        ix = rows[:, None]
        age = t[:, :, None] - order[:, None]
        legal = (~self.first[rows, :n, None].transpose(1, 2)) & (
            (age >= 5) | (self.life[rows, :n][:, None] < self.life[ix, t][:, :, None])
        )
        if self.agent.check:
            assert not (legal & (age <= 0)).any()
        if "past" in self.agent.disable:
            legal &= age <= 8
        query = self.fields(ix, t)
        if online:
            k, v = [z[rows, :n] for z in self.projections[read.name]]
            q = self.agent.family.ask[read.name](*query)
            cues = torch.einsum("bthd,bjhd->btjh", q, self.code[rows, :n]).float() / D**0.5
        else:
            key, val = self.vectors(rows, order)
            k, v = read.project(key, val)
            cues = self.agent.family.score(read.name, self.fields(ix, order), query, read.name == "eye")
        if self.agent.arm == "absent" or read.name in self.agent.disable:
            cues = cues * 0
        if read.name + "_off" in self.agent.disable:
            legal = legal & False
        return NS(k=k, v=v, elapsed=age, mask=legal, cue=cues, observe=observe, check=self.agent.check)
