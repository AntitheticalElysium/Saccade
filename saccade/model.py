"""AP1's networks (saccade/design/AGENT.md): perception, the Mamba belief, the space-time denoiser with shortcut forcing,
the one memory that both ask (asking.py), and the grounding, outcome and movement heads.
Every number comes from saccade/m0.yaml (cfg); reasons live in the design.
Shapes: N = 81 periphery cells (9 x 9, rows 7-8 the HUD), G = 9 glimpse cells (a 3 x 3 window), K memory tokens.
"""
import copy, itertools, math
from dataclasses import dataclass, fields

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from saccade import asking as AS, fused as FU

GRID, CELL, N, G = 9, 7, 81, 9
SYMLOG = lambda x: torch.sign(x) * torch.log1p(x.abs())


def mlp(sizes, act=nn.GELU):
    layers = []
    for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
        layers += [nn.Linear(a, b)] + ([act()] if i < len(sizes) - 2 else [])
    return nn.Sequential(*layers)


def out_map(x: Tensor, s: float) -> Tensor:
    """Token scale (WORLD.md): layer norm over the token's channels without affine, then C(z) = s tanh(z / s)."""
    return s * torch.tanh(F.layer_norm(x.float(), x.shape[-1:]) / s)


def window(fix: Tensor) -> Tensor:
    """Fixation centres [..., 2] (row, col) -> the 9 cell indices of their 3 x 3 window, row-major [..., 9]."""
    d = torch.arange(-1, 2, device=fix.device)
    r, c = fix[..., 0, None, None] + d[:, None], fix[..., 1, None, None] + d[None, :]
    return (r * GRID + c).flatten(-2)


CENTRES = torch.cartesian_prod(torch.arange(1, GRID - 1), torch.arange(1, GRID - 1))     # the 49 fixations, row-major
WINDOWS = window(CENTRES)                                                                # their cells [49, 9]


def crop(frames: Tensor, fix: Tensor) -> Tensor:
    """uint8 frames [..., 63, 63, 3] -> the full-resolution 3 x 3-cell crop at the fixation [..., 21, 21, 3]."""
    n = CELL
    lead, f, x = frames.shape[:-3], frames.reshape(-1, *frames.shape[-3:]), fix.reshape(-1, 2)
    a = torch.arange(3 * n, device=frames.device)
    r, c = (x[:, 0, None] - 1) * n + a, (x[:, 1, None] - 1) * n + a
    return f[torch.arange(len(f), device=f.device)[:, None, None], r[:, :, None], c[:, None, :]].reshape(*lead, 3 * n, 3 * n, 3)


def cell_pixels(crop_: Tensor) -> Tensor:
    """[..., 21, 21, 3] -> per cell of the window [..., 9, 7 x 7 x 3 = 147], cells row-major."""
    n = CELL
    x = crop_.reshape(*crop_.shape[:-3], 3, n, 3, n, 3).transpose(-4, -3)
    return x.reshape(*crop_.shape[:-3], G, n * n * 3)


@dataclass
class Percept:
    p: Tensor                                                            # [..., 81, 16] periphery tokens
    g: Tensor                                                            # [..., 9, 64] glimpse tokens, window order
    v: Tensor                                                            # [..., 8] lighting latent
    fix: Tensor                                                          # [..., 2] fixation centre (row, col)

    def parts(self):
        return self.p, self.g, self.v

    def replace(self, p, g, v):
        return Percept(p, g, v, self.fix)


class Perception(nn.Module):
    """Lighting latent from pooled frame statistics; periphery = shared MLP on each cell at reduced acuity, FiLM by the
    lighting latent; fovea = small conv on the full-resolution crop, one token per cell; every token through out_map."""

    def __init__(self, cfg):
        super().__init__()
        pp, pl, pf = (cfg["perception"][k] for k in ("periphery", "lighting", "fovea"))
        self.acuity, self.s = pp["acuity"], cfg["perception"]["tanh_clamp"]
        h = pp["hidden"]
        self.light = mlp([6, *pl["hidden"], pl["dim"]])
        self.p_layers = nn.ModuleList([nn.Linear(3 * self.acuity ** 2, h[0]), nn.Linear(h[0], h[1])])
        self.p_out = nn.Linear(h[1], pp["token_dim"])
        self.film = nn.ModuleList([nn.Linear(pl["dim"], 2 * w) for w in h])
        for f in self.film:
            nn.init.zeros_(f.weight), nn.init.zeros_(f.bias)
        ch = pf["channels"]
        self.fovea = nn.Sequential(nn.Conv2d(3, ch, 3, padding=1), nn.GELU(), nn.Conv2d(ch, ch, 3, padding=1), nn.GELU(),
                                   nn.Conv2d(ch, ch, CELL, stride=CELL), nn.GELU(),
                                   nn.Conv2d(ch, pf["token_dim"], 3, padding=1))

    def periphery(self, frames: Tensor):
        """The observation available before fixation."""
        lead = frames.shape[:-3]
        f, n = frames.reshape(-1, *frames.shape[-3:]), CELL
        x = f.float() / 255
        v = out_map(self.light(torch.cat([x.mean((1, 2)), x.std((1, 2))], -1)), self.s)
        cells = f.reshape(-1, GRID, n, GRID, n, 3).permute(0, 1, 3, 5, 2, 4).reshape(-1, 3, n, n).float()
        cells = torch.round(F.adaptive_avg_pool2d(cells, self.acuity))
        h = cells.reshape(len(f), N, -1) / 127.5 - 1
        for layer, film in zip(self.p_layers, self.film):
            gain, shift = film(v).unsqueeze(1).chunk(2, -1)
            h = F.gelu(layer(h)) * (1 + gain) + shift
        p = out_map(self.p_out(h), self.s)
        return p.reshape(*lead, N, -1), v.reshape(*lead, -1)

    def sharp(self, crops: Tensor) -> Tensor:
        """Encode real pixels at the selected fixation."""
        c = crops.permute(0, 3, 1, 2).float() / 127.5 - 1
        return out_map(self.fovea(c).flatten(2).transpose(1, 2), self.s)

    def forward(self, frames: Tensor, fix: Tensor) -> Percept:
        p, v = self.periphery(frames)
        flat = frames.reshape(-1, *frames.shape[-3:])
        g = self.sharp(crop(flat, fix.reshape(-1, 2)))
        return Percept(p, g.reshape(*frames.shape[:-3], G, -1), v, fix)


# ---- belief: Mamba-3 over the percepts and commands, with its read of the experience store ----

@dataclass(frozen=True)
class Mamba3Carry:
    angle: Tensor                                                        # B, heads, rope angles (cumulative)
    ssm: Tensor                                                          # B, heads, headdim, d_state; FP32
    k: Tensor                                                            # B, heads, d_state: the last input's key and value
    v: Tensor                                                            # B, heads, headdim   (trapezoidal step)


class FunctionalMamba3(nn.Module):
    """Official Mamba-3 (Lahoti et al., ICLR 2026; installed mamba_ssm 2.3.2 modules/mamba3.py, SISO) with a carried
    state. The module's forward exposes no initial state; its kernel does (mamba3_siso_combined: Input_States,
    return_final_states, cu_seqlens), so this is the module's own forward, line for line, with state passing. seq_idx is
    LOCAL, 0 for the segment continuing the carried state and incremented at each episode start: each stream's chunk is
    split there into variable-length segments, and every segment but the first starts at zero."""

    def __init__(self, b):
        super().__init__()
        from mamba_ssm.modules.mamba3 import Mamba3

        self.core = Mamba3(d_model=b["width"], d_state=b["d_state"], expand=b["expand"], headdim=b["headdim"],
                           ngroups=b["ngroups"], is_mimo=False, chunk_size=b["chunk_size"], layer_idx=0)

    def initial(self, batch: int, device=None) -> Mamba3Carry:
        c, dev = self.core, device or self.core.in_proj.weight.device
        return Mamba3Carry(torch.zeros(batch, c.nheads, c.num_rope_angles, device=dev),
                           torch.zeros(batch, c.nheads, c.headdim, c.d_state, device=dev),
                           torch.zeros(batch, c.nheads, c.d_state, device=dev), torch.zeros(batch, c.nheads, c.headdim, device=dev))

    def forward(self, inputs: Tensor, carry: Mamba3Carry, seq_idx: Tensor | None = None, backend: str | None = None):
        from einops import rearrange
        from mamba_ssm.modules.mamba3 import heavy_tail_activation
        from mamba_ssm.ops.triton.mamba3.mamba3_siso_combined import mamba3_siso_combined

        c = self.core
        Bn, L, _ = inputs.shape
        z, x, B, C, dd_dt, dd_A, trap, angles = torch.split(c.in_proj(inputs), [
            c.d_inner, c.d_inner, c.d_state * c.num_bc_heads, c.d_state * c.num_bc_heads, c.nheads, c.nheads, c.nheads,
            c.num_rope_angles], dim=-1)
        z = rearrange(z, "b l (h p) -> b l h p", p=c.headdim)
        x = rearrange(x, "b l (h p) -> b l h p", p=c.headdim)
        B = rearrange(B, "b l (r g n) -> b l r g n", r=1, g=c.num_bc_heads)
        C = rearrange(C, "b l (r g n) -> b l r g n", r=1, g=c.num_bc_heads)
        A = torch.clamp(-heavy_tail_activation(dd_A.to(torch.float32)), max=-c.A_floor)
        DT = F.softplus(dd_dt + c.dt_bias)
        ADT = A * DT
        angles = angles.unsqueeze(-2).expand(-1, -1, c.nheads, -1).to(torch.float32)
        B, C = c.B_norm(B), c.C_norm(C)
        if backend == "contiguous":
            if seq_idx is not None:
                raise ValueError("Contiguous Mamba segments use an explicitly reset carry")
            cu = torch.arange(Bn + 1, device=inputs.device, dtype=torch.int32) * L
            states = carry.angle, carry.ssm, carry.k, carry.v
            last = slice(None)
        else:
            seg = torch.zeros(Bn, L, dtype=torch.long, device=inputs.device) if seq_idx is None else seq_idx.long()
            new = torch.ones_like(seg, dtype=torch.bool)
            new[:, 1:] = seg[:, 1:] != seg[:, :-1]
            stream, start = new.nonzero(as_tuple=True)                   # segments, stream-major
            cu = torch.cat([stream * L + start, torch.tensor([Bn * L], device=inputs.device)]).to(torch.int32)
            cont = (seg[stream, start] == 0)[:, None]
            pick = lambda s: torch.where(cont.view(-1, *[1] * (s.dim() - 1)), s[stream], torch.zeros_like(s[stream]))
            states = tuple(pick(s) for s in (carry.angle, carry.ssm, carry.k, carry.v))
            last = torch.cat([stream[1:] != stream[:-1], torch.tensor([True], device=inputs.device)])
        flat = lambda t: t.reshape(1, Bn * L, *t.shape[2:])
        heads = lambda t: rearrange(t.reshape(1, Bn * L, -1), "b l h -> b h l")
        y, kernel_angle, ssm, k, v = mamba3_siso_combined(
            Q=flat(C.squeeze(2)), K=flat(B.squeeze(2)), V=flat(x), ADT=heads(ADT), DT=heads(DT), Trap=heads(trap),
            Q_bias=c.C_bias.squeeze(1), K_bias=c.B_bias.squeeze(1), Angles=flat(angles), D=c.D,
            Z=flat(z) if not c.is_outproj_norm else None, chunk_size=c.chunk_size, Input_States=states,
            return_final_states=True, cu_seqlens=cu)
        y = rearrange(y.reshape(Bn, L, c.nheads, c.headdim), "b l h p -> b l (h p)")
        if c.is_outproj_norm:
            y = c.norm(y, rearrange(z, "b l h p -> b l (h p)"))
        # The kernel casts Angles to bf16 and returns the final angle state in that dtype (angle_dt_fwd allocates it as
        # the input's), so a carried angle in [0, 2 pi) was rounded to ~0.01-0.025 rad at every chunk boundary
        # (measured: 0.065 rad after 8 chunks, keys rotated wrongly, chunked != contiguous by 0.3-0.55%). The same
        # angle kernel on fp32 copies of the bf16 values the main kernel used gives the fp32 state it kept internally.
        from mamba_ssm.ops.triton.mamba3.angle_dt import angle_dt_fwd
        with torch.no_grad():
            _, angle = angle_dt_fwd(flat(angles).to(torch.bfloat16).float(), heads(DT).float().contiguous(),
                                    init_state=states[0].float().contiguous(), chunk_size=c.chunk_size,
                                    return_output_state=True, cu_seqlens=cu)
        # Across calls in the same loss, carry the fused endpoint's derivative as well as the precise value.
        # The higher-precision recomputation above runs without autograd. The trainer still detaches between updates.
        if torch.is_grad_enabled() and kernel_angle.requires_grad:
            endpoint = kernel_angle.float()
            angle = angle + (endpoint - endpoint.detach())
        return c.out_proj(y.to(x.dtype)), Mamba3Carry(angle[last], ssm[last].float(), k[last], v[last])


@dataclass(frozen=True)
class Past:
    """What Mamba may ask in B streams: the earlier moments of their worlds. key [B, R, M]: their part of the shared key; what [B, R, c]: what Mamba reads of them; born [B, R]:
    the row in which each was lived (-1: no moment of this world); now [B]: the next frame's row."""
    key: Tensor
    what: Tensor
    born: Tensor
    now: Tensor

    def reset(self, first, fresh):
        """Before a frame that starts a life (first [B]) its world's past stays; before one that starts a world (fresh [B]) nothing is left."""
        return Past(self.key, self.what, torch.where(fresh[:, None], -1, self.born), self.now)

    def after(self, steps, fresh=None):
        """The past for the frames that follow `steps` more; fresh [B, steps]: those that start a world."""
        return Past(self.key, self.what, self.born if fresh is None else torch.where(fresh.any(1, keepdim=True), -1, self.born), self.now + steps)


class Recollection(nn.Module):
    """How Mamba asks the memory (EYE_AND_MEMORY.md, One way of asking), in rounds: before each of `layers`, every percept token asks the earlier moments of its world, with
    questions and a read-in of that round's own. The first round is formed below the place where answers enter, so it hears none; a later one has heard the rounds before it, in
    this step and in the steps before (20261227_mamba_rounds). At first its questions hold nothing, so each blends the whole past, over a span of its own (what served best in
    20261223_own_errors); what to put in them, to ask in moments like this one, is learned. Each round reads its own view of a moment, made from what the organs delivered, at the time
    of asking: nothing has to be learned about writing. It is told how strong the match was and how old. The answers enter through a small network that starts at zero.
    In training a chunk's frames are computed at once, `every` at a time, and may ask the rows before them (train.believed)."""

    def __init__(self, W, cfg, fields):
        super().__init__()
        a = cfg["memory"]["asking"]
        m = a["mamba"]
        self.layers, self.every, self.fields, self.room = m["layers"], m["every"], [fields], 1   # (in a list: the key is the memory's, not Mamba's); room: rows of a past of constant size
        self.view = nn.Linear(sum(fields.moments.values()), len(self.layers) * m["values"])      # what each round reads of a moment, side by side
        self.question = nn.ModuleList(AS.Question(W, [a["view_moment"]] * (a["slots"] * a["views"]), m["heads"], m) for _ in self.layers)
        self.read = nn.ModuleList(nn.Sequential(nn.Linear(W + m["heads"] * (m["values"] + 2), m["hidden"]), nn.SiLU(), nn.Linear(m["hidden"], W)) for _ in self.layers)
        for r in self.read:
            nn.init.zeros_(r[-1].weight), nn.init.zeros_(r[-1].bias)

    def nothing(self, n, device, rows=1):
        return Past(torch.zeros(n, rows, self.question[0].D, device=device), torch.zeros(n, rows, self.view.out_features, device=device),
                    torch.full((n, rows), -1, device=device), torch.zeros(n, dtype=torch.long, device=device))

    def past(self, store, rows=None, t=None):
        """The past of a store's streams, as the frames from row t on may ask it (None: those that come next). rows: how many to make room for (None: as many as there are)."""
        f, now, stop = self.fields[0], t or store.t, min(t or store.t, store.t)
        rows = rows or stop
        codes, there = store.split(f, slice(0, rows))
        world, row = store.world[:, :rows], torch.arange(rows, device=store.world.device)
        with torch.autocast(world.device.type, enabled=False):
            whole = f.whole(codes, there)
            key, what = f.moment(codes, there, whole), self.view(whole)
        return Past(key, what, torch.where((world == world[:, stop - 1:stop]) & (world >= 0) & (row < stop), row, -1), torch.full((len(world),), now, device=world.device))

    def forward(self, x, past, fresh, k):
        """Round k: the residual stream x [B, 2 T, W] of (percept, action) pairs -> x with the answers added to the percepts. fresh [B, T]: the frames that start a world."""
        with torch.autocast(x.device.type, enabled=False):
            p, a = x[:, ::2].float(), x[:, 1::2].float()
            gone = p.new_zeros(p.shape[:2], dtype=torch.bool) if fresh is None else fresh.cumsum(1) > 0
            args = p, past.key, past.what, past.born, past.now, gone, k
            p = p + (checkpoint(self.ask, *args, use_reentrant=False, preserve_rng_state=False) if torch.is_grad_enabled() else self.ask(*args))   # its steps are made again, not kept
            return torch.stack([p, a], 2).flatten(1, 2).to(x.dtype)

    def ask(self, p, key, what, born, now, gone, k):
        """The percepts p [B, T, W] ask, in round k; gone [B, T]: whether another world has begun since. -> what they add to themselves."""
        q, what = self.question[k], what.unflatten(-1, (len(self.layers), -1))[:, :, k]
        y, count, recent, none = (z.squeeze(2) for z in q(p[:, :, None], self.fields[0].there()[-q.P:]))          # [B, T, heads, ..]
        ok = (born >= 0)[:, None] & ~gone[..., None]                                                              # [B, T, R]
        age = (now[:, None, None] + torch.arange(p.shape[1], device=p.device)[:, None] - born[:, None]).clamp(min=1).float().log()
        newest = torch.where(ok, age, torch.inf).amin(-1, keepdim=True)
        z = torch.einsum("bthm,brm->bthr", y * count[..., q.part], key) - recent[..., None] * (age - newest.nan_to_num(posinf=0.))[:, :, None]
        w = torch.cat([none[..., None], z.masked_fill(~ok[:, :, None], -torch.inf)], -1).softmax(-1)[..., 1:]     # [B, T, heads, R], beside "nothing"
        told = torch.cat([torch.bmm(w.flatten(1, 2), what).view(*w.shape[:3], -1), w.sum(-1, keepdim=True), (w * age[:, :, None]).sum(-1, keepdim=True) / 8], -1)
        if self.tally is not None:
            self.tally.append((y, count, recent, none, w))
        return self.read[k](torch.cat([q.norm(p), told.flatten(-2)], -1))
    tally = None                                                         # a list that receives every round's questions and what they weigh, when someone wants to look at them


class SpatialFusion(nn.Module):
    """Joint coarse/fine evidence in crop coordinates; replaces the raw fine-to-belief path."""

    def __init__(self, periphery_dim, fine_dim, lighting_dim, hidden, clamp):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(periphery_dim + fine_dim + lighting_dim, hidden), nn.GELU(),
                                 nn.Linear(hidden, fine_dim))
        self.clamp = clamp

    def forward(self, P: Percept, cells: Tensor) -> Tensor:
        index = cells[..., None].expand(*cells.shape, P.p.shape[-1])
        coarse = P.p.gather(-2, index)
        light = P.v.unsqueeze(-2).expand(*P.g.shape[:-1], P.v.shape[-1])
        return out_map(self.net(torch.cat([coarse, P.g, light], -1)), self.clamp)


class Belief(nn.Module):
    """Mamba over the interleaved sequence [percept_t + reward + termination], [a_t]. The output after the percept token
    is the corrected belief b_t (what the actor reads); after the action token, the predicted belief of t + 1, projected
    to K memory tokens for the denoiser. The percept enters flattened and linearly projected (DRAMA), beside its spatial
    record, projected per cell first; glimpse tokens, joined with the coarse tokens under them (SpatialFusion), are
    placed on a 9 x 9 canvas at their fixation's cells, with a mask, so the projection has weights per screen position."""

    def __init__(self, cfg, fields):
        """fields: the memory's shared key (asking.Fields), which Mamba asks through."""
        super().__init__()
        b, pc = cfg["belief"], cfg["perception"]
        W, self.K, Wd = b["width"], cfg["denoiser"]["memory_tokens"], cfg["denoiser"]["width"]
        self.percept_in = nn.Linear(N * (pc["periphery"]["token_dim"] + pc["fovea"]["token_dim"] + 1)
                                    + pc["lighting"]["dim"], W)
        self.outcome_in = nn.Linear(2, W)
        self.action = nn.Embedding(cfg["data"]["actions"], W)
        self.norms = nn.ModuleList([nn.RMSNorm(W, eps=b["norm_eps"]) for _ in range(b["layers"])])
        self.mixers = nn.ModuleList([FunctionalMamba3(b) for _ in range(b["layers"])])
        self.final_norm = nn.RMSNorm(W, eps=b["norm_eps"])
        self.memory_out = nn.Linear(W, self.K * Wd)
        c = pc["periphery"]["token_dim"]
        self.spatial_fusion = SpatialFusion(c, pc["fovea"]["token_dim"], pc["lighting"]["dim"], b["fusion_hidden"], pc["tanh_clamp"])
        self.record_in = nn.Sequential(nn.Linear(Record.size(cfg), c), nn.Flatten(-2), nn.Linear(N * c, W))
        self.recollection = Recollection(W, cfg, fields)

    def initial(self, batch: int, device=None, rows=1):
        return (*(m.initial(batch, device) for m in self.mixers), self.recollection.nothing(batch, device or self.memory_out.weight.device, rows))

    def percept_embed(self, P: Percept, record: Tensor) -> Tensor:
        """record [.., 81, dim]: the spatial history's state after this percept's frame."""
        cells = window(P.fix)
        fine = self.spatial_fusion(P, cells)
        canvas = fine.new_zeros(*fine.shape[:-2], N, fine.shape[-1]).scatter(-2, cells[..., None].expand_as(fine), fine)
        mask = P.g.new_zeros(*P.g.shape[:-2], N).scatter(-1, cells, 1.0)
        return self.percept_in(torch.cat([P.p.flatten(-2), canvas.flatten(-2), mask, P.v], -1)) + self.record_in(record)

    def tokens(self, embed: Tensor, reward: Tensor, terminated: Tensor, action: Tensor) -> Tensor:
        """[B, T, W] percept embeddings + outcomes, actions [B, T] -> interleaved [B, 2T, W]."""
        pt = embed + self.outcome_in(torch.stack([SYMLOG(reward), terminated.float()], -1).to(embed.dtype))
        return torch.stack([pt, self.action(action).to(pt.dtype)], 2).flatten(1, 2)

    def forward(self, x: Tensor, carry, seq_idx: Tensor | None = None, backend: str | None = None, fresh: Tensor | None = None):
        """seq_idx [B, 2 T]: the tokens' life within the chunk (0: the carried one). The carry's last entry is the
        past it may ask; fresh [B, T]: the frames that start a new world (None: every life is one)."""
        out = []
        if seq_idx is not None and fresh is None:
            life = seq_idx[:, ::2]
            fresh = life != F.pad(life[:, :-1], (1, 0))
        for i, (norm, mixer, c) in enumerate(zip(self.norms, self.mixers, carry)):
            if i in self.recollection.layers:
                x = self.recollection(x, carry[-1], fresh, self.recollection.layers.index(i))
            y, c = mixer(norm(x), c, seq_idx, backend)
            x = x + y
            out.append(c)
        return self.final_norm(x), (*out, carry[-1].after(x.shape[1] // 2, fresh))

    def memory(self, b: Tensor) -> Tensor:
        return self.memory_out(b).unflatten(-1, (self.K, -1))


def carry_rows(carry, rows):
    return tuple(type(c)(*(getattr(c, f.name)[rows] for f in fields(c))) for c in carry)


def carry_put(carry, rows, part):
    for c, p in zip(carry, part):
        for f in fields(c):
            getattr(c, f.name)[rows] = getattr(p, f.name).detach().to(getattr(c, f.name).dtype)


# ---- denoiser: Dreamer-4-style space-time transformer, adaLN-Zero (DiT), shortcut forcing ----

def rope(x: Tensor, ang: Tensor) -> Tensor:
    """Rotate adjacent channel pairs of x [..., n, hd] by angles [..., n, hd / 2]."""
    x2 = x.float().unflatten(-1, (-1, 2))
    cos, sin = ang.cos(), ang.sin()
    out = torch.stack([x2[..., 0] * cos - x2[..., 1] * sin, x2[..., 0] * sin + x2[..., 1] * cos], -1)
    return out.flatten(-2).to(x.dtype)


class Attention(nn.Module):
    def __init__(self, W, H):
        super().__init__()
        self.H, self.hd = H, W // H
        self.qkv, self.out = nn.Linear(W, 3 * W, bias=False), nn.Linear(W, W)
        self.qn, self.kn = nn.RMSNorm(self.hd), nn.RMSNorm(self.hd)          # QK-norm (Dreamer 4)

    def project(self, h: Tensor, ang: Tensor):
        """h [..., n, W], angles [..., n, hd / 2] -> q, k, v [..., H, n, hd] (RoPE on q and k). The chunked training
        pass (h [B, T > 1, n, W], one angle row per token) on CUDA under bf16 autocast: one fused kernel (fused.py)."""
        if (h.ndim == 4 and h.shape[1] > 1 and self.hd == 64 and ang.shape[:-1] == h.shape[:-1] and not ang.requires_grad
                and self.qn.eps is None and self.kn.eps is None and FU.bf16_autocast(h)):
            heads = FU.NormalizedRotary.apply(self.qkv(h).unflatten(-1, (3, self.H, self.hd)), self.qn.weight,
                                              self.kn.weight, ang)
            return tuple(t.transpose(-2, -3) for t in heads)
        q, k, v = (t.transpose(-3, -2) for t in self.qkv(h).unflatten(-1, (3, self.H, self.hd)).unbind(-3))
        a = ang.unsqueeze(-3)                                                # [..., H, n, hd]
        return rope(self.qn(q), a), rope(self.kn(k), a), v

    def attend(self, q, k, v, mask=None):
        """q [..., H, n, hd], k / v [..., H, m, hd], mask broadcastable to [..., 1, n, m]; flattened to 4-D for SDPA."""
        lead = q.shape[:-3]
        q4, k4, v4 = (t.reshape(-1, *t.shape[-3:]) for t in (q, k, v))
        m4 = None if mask is None else mask.expand(*lead, 1, q.shape[-2], k.shape[-2]).reshape(-1, 1, q.shape[-2], k.shape[-2])
        o = F.scaled_dot_product_attention(q4, k4, v4, attn_mask=m4).reshape(*lead, *q.shape[-3:])
        return self.out(o.transpose(-3, -2).flatten(-2))


class Block(nn.Module):
    """Pre-norm RMSNorm block with adaLN-Zero modulation; space-only or dense temporal attention (Dreamer 4), SwiGLU MLP."""

    def __init__(self, W, H, hidden, temporal):
        super().__init__()
        self.temporal = temporal
        self.n1, self.n2 = nn.RMSNorm(W, elementwise_affine=False), nn.RMSNorm(W, elementwise_affine=False)
        self.attn = Attention(W, H)
        self.gate_up, self.down = nn.Linear(W, 2 * hidden, bias=False), nn.Linear(hidden, W, bias=False)
        self.mod = nn.Linear(W, 6 * W)
        nn.init.zeros_(self.mod.weight), nn.init.zeros_(self.mod.bias)

    def mlp(self, h):
        a, b = self.gate_up(h).chunk(2, -1)
        return self.down(F.silu(a) * b)

    def forward(self, x, c, ang, mask=None, cache=None, phys=None, pkv=None, place=None, heard=None):
        """x [B, T, n, W]. c = the (physical, glimpse) conditionings [B, T, W], applied to their token groups (glimpse
        tokens N:N+G, the rest physical), or one conditioning in a glimpse-only pass (x = the 9 glimpse tokens). Spatial: ang [B, T, n, hd/2]; with phys (the physical token indices) the physical queries attend
        only to physical keys, whose keys / values are returned; pkv (glimpse-only pass): those keys / values, around
        which the glimpse's own are placed in the full frame's order. Temporal: dense_time (mask = its window, cache =
        streaming, pkv = this frame's full keys / values in a glimpse-only pass). place: the place memory's read at this
        layer, x -> x, after the attention (PlaceMemory). heard: a list that receives the keys and values of every token that a
        frame's tokens attend to (what the motor reads: motor.Motor): spatial [B, T, H, n, hd], temporal [B H, T, (w + 1) n, hd].
        The chunked factorised training pass on CUDA under bf16 autocast runs fused kernels (fused.py), the same
        computation with the same rounding sites."""
        if (isinstance(c, tuple) and phys is not None and pkv is None and x.shape[1] > 1 and x.shape[2] <= 128
                and x.shape[-1] % 32 == 0 and x.is_contiguous() and FU.bf16_autocast(x)):
            p, g = (self.mod(F.silu(z)) for z in c)                       # [B, T, 6W]: shift, scale, gate; shift, scale, gate
            W = x.shape[-1]
            mix = lambda t, i, add: FU.Modulate.apply(t, p[..., i * W:(i + 1) * W], g[..., i * W:(i + 1) * W], add, N, G)
            norm = lambda t, i: FU.NormModulate.apply(t, p[..., i * W:(i + 2) * W], g[..., i * W:(i + 2) * W], N, G)
            h = norm(x.float(), 0)
            if self.temporal:
                a, new = self.dense_time(h, ang, mask, cache, phys, heard=heard)
            else:                                                        # physical rows = phys (Denoiser.phys)
                qp, kp, vp, qg, kg, vg = FU.Split.apply(*self.attn.project(h, ang), N, G)
                new = kp, vp
                sdpa = lambda qq, kk, vv: self.attn.out(F.scaled_dot_product_attention(
                    qq.flatten(0, 1), kk.flatten(0, 1), vv.flatten(0, 1)).unflatten(0, qq.shape[:2]).transpose(-2, -3).flatten(-2))
                ap, ag = sdpa(qp, kp, vp), sdpa(qg, kg, vg)
                if heard is not None:
                    heard.append((kg, vg))
                a = torch.cat((ap[:, :, :N], ag, ap[:, :, N:]), 2)
            x = mix(a, 2, x)
            x = x if place is None else place(x)
            return mix(self.down(FU.SwiGLU.apply(self.gate_up(norm(x.float(), 3)))), 5, x), new
        if isinstance(c, tuple):
            (sh1, sc1, g1, sh2, sc2, g2), mg = (self.mod(F.silu(z)).unsqueeze(2).chunk(6, -1) for z in c)
            grp = lambda t, f: torch.cat([f(t[:, :, :N], 0), f(t[:, :, N:N + G], 1), f(t[:, :, N + G:], 0)], 2)
            pick = lambda i, j: (sh1, sc1, g1, sh2, sc2, g2)[i] if j == 0 else mg[i]
            h = grp(self.n1(x), lambda t, j: t * (1 + pick(1, j)) + pick(0, j))
        else:
            sh1, sc1, g1, sh2, sc2, g2 = self.mod(F.silu(c)).unsqueeze(2).chunk(6, -1)
            h = self.n1(x) * (1 + sc1) + sh1
        new = None
        if not self.temporal:
            q, k, v = self.attn.project(h, ang)
            if pkv is not None:
                k, v = (torch.cat([pt[..., :N, :], t, pt[..., N:, :]], -2) for pt, t in zip(pkv, (k, v)))
            if heard is not None:
                heard.append((k, v))
            if phys is None:                                                 # glimpse-only pass: every key
                a = self.attn.attend(q, k, v)
            else:
                sel = lambda t: t.index_select(-2, phys)
                new = sel(k), sel(v)
                ap, ag = self.attn.attend(sel(q), *new), self.attn.attend(q[..., N:N + G, :], k, v)
                a = torch.cat([ap[:, :, :N], ag, ap[:, :, N:]], 2)
        else:
            a, new = self.dense_time(h, ang, mask, cache, phys, pkv, heard)
        if isinstance(c, tuple):
            x = x + grp(a, lambda t, j: t * pick(2, j))
            x = x if place is None else place(x)
            return x + grp(self.mlp(grp(self.n2(x), lambda t, j: t * (1 + pick(4, j)) + pick(3, j))), lambda t, j: t * pick(5, j)), new
        x = x + g1 * a
        x = x if place is None else place(x)
        return x + g2 * self.mlp(self.n2(x) * (1 + sc2) + sh2), new

    def dense_time(self, h, ang, win=None, cache=None, phys=None, cur=None, heard=None):
        """Dense temporal attention, Dreamer 4's long-context layers before its "time factorized long context" step
        (2509.24527 Table 2, FVD 71 -> 91 when factorised): every token of a frame attends every token of its own frame
        and of the window's earlier frames, with 1D RoPE over frame positions, except that physical queries never read
        the glimpse keys of their own frame (AGENT.md decision 1). h [B, T, n, W], ang [B, T, n, hd/2] per token
        (Denoiser.time_angles). Chunked: win = (frame index [T, w + 1] oldest first, allowed [B, T, w + 1]). Streaming
        (T = 1): cache = this layer's (k, v) of the committed frames [B, F, H, n, hd] (or None); this frame's (k, v) is
        returned to commit. Glimpse-only pass (h = the 9 glimpse tokens): cur = this frame's full (k, v) from the full
        step, its glimpse rows replaced. Chunked on CUDA under bf16 autocast (the training pass): the windows are views of
        the padded keys / values."""
        q, k, v = self.attn.project(h, ang)                              # [B, T, H, n, hd]
        if win is not None and FU.bf16_autocast(h):
            (idx, ok), n = win, h.shape[2]
            w, (B, _, H) = idx.shape[1] - 1, q.shape[:3]
            kw, kwg = FU.Windows.apply(k, w)                             # [B H, T, (w + 1) n, hd], slot w the frame itself; one view for each search
            vw = F.pad(v.transpose(1, 2), (0, 0, 0, 0, w, 0)).unfold(2, w + 1, 1).movedim(-1, 3).flatten(3, 4).flatten(0, 1)
            if heard is not None:
                heard.append((kwg, vw))
            allowed = ok[:, None, :, None].repeat_interleave(n, -1)
            token = torch.arange((w + 1) * n, device=h.device)
            physical = (token % n < N) | (token % n >= N + G) | (token < w * n)

            def attend(qq, mask, keys):
                o = F.scaled_dot_product_attention(qq.flatten(0, 1), keys, vw, attn_mask=mask.expand(-1, H, -1, -1, -1).flatten(0, 1))
                return self.attn.out(o.unflatten(0, (B, H)).permute(0, 2, 3, 1, 4).flatten(-2))
            qh = q.transpose(1, 2)
            ap = attend(torch.cat((qh[..., :N, :], qh[..., N + G:, :]), -2), allowed & physical, kw)
            ag = attend(qh[..., N:N + G, :], allowed, kwg)
            return torch.cat([ap[:, :, :N], ag, ap[:, :, N:]], 2), (k, v)
        if cur is not None:
            k, v = (torch.cat([c[..., :N, :], t, c[..., N + G:, :]], -2) for c, t in zip(cur, (k, v)))
        new, n = (k, v), k.shape[-2]
        if win is not None:                                              # [B, H, T, (w + 1) n, hd] from shifted slices of
            idx, ok = win                                                # the front-padded frames (slot j = frame t - (w - j)):
            w, T = idx.shape[1] - 1, idx.shape[0]                        # an index gather's backward would accumulate the
            pad = lambda t: F.pad(t.transpose(1, 2), (0, 0, 0, 0, w, 0))  # repeated frames with atomics (not bitwise)
            kw, vw = (torch.stack([p[:, :, j:j + T] for j in range(w + 1)], 3).flatten(3, 4) for p in (pad(k), pad(v)))
            allowed = ok[:, None, :, None].repeat_interleave(n, -1)         # [B, 1, T, 1, (w + 1) n]: broadcast, never expanded
        else:
            if cache is not None and cache[0] is not None:
                k, v = torch.cat([cache[0], k], 1), torch.cat([cache[1], v], 1)         # [B, F + 1, H, n, hd]
            kw, vw = (t.permute(0, 2, 1, 3, 4).flatten(2, 3)[:, :, None] for t in (k, v))   # [B, H, 1, (F + 1) n, hd]
            allowed = None
        if heard is not None:
            heard.append((kw.flatten(0, 1), vw.flatten(0, 1)))
        qh = q.transpose(1, 2)                                           # [B, H, T, n, hd]

        def attend(qq, mask):                                            # SDPA on 4-D [B H, T, ., hd] (fused kernels)
            B, H, T = kw.shape[:3]
            m = None if mask is None else mask.expand(B, H, T, 1, kw.shape[-2]).reshape(B * H, T, 1, -1)
            o = F.scaled_dot_product_attention(qq.reshape(B * H, T, *qq.shape[-2:]), kw.reshape(B * H, T, *kw.shape[-2:]),
                                               vw.reshape(B * H, T, *vw.shape[-2:]), attn_mask=m)
            return self.attn.out(o.unflatten(0, (B, H)).permute(0, 2, 3, 1, 4).flatten(-2))
        if cur is not None:                                              # glimpse-only pass: its queries read every key
            return attend(qh, allowed), new
        physical = torch.zeros(n, dtype=torch.bool, device=h.device).index_fill(0, phys, True).repeat(kw.shape[-2] // n)
        physical[:-n] = True                                             # the frame's own slot is the last n keys
        ap = attend(qh.index_select(-2, phys), physical if allowed is None else allowed & physical)
        ag = attend(qh[..., N:N + G, :], allowed)
        return torch.cat([ap[:, :, :N], ag, ap[:, :, N:]], 2), new


class Denoiser(nn.Module):
    """Tokens per frame: 81 periphery (at their cells), 9 glimpse (at their fixation's cells), 1 lighting, K memory
    (the predicted belief). Positions: learned absolute 2D + axial 2D RoPE for cell tokens (Heo et al.), none for
    lighting and memory; 1D RoPE over frames in the dense temporal layers, whose slowest bands carry the location code
    (spatial_rope). Each periphery token also reads its cell's spatial record through the previous frame (record_read). Factorised
    (decision 1): physical tokens never attend to their own frame's glimpse tokens, only to the earlier frames' in the
    temporal layers, and the two groups have their own noise levels and adaLN conditioning (UniDiffuser). Conditioning
    per frame and group: discrete embeddings of the shortcut signal level and step size (Dreamer 4) plus the previous
    action's embedding (zero at an episode's first frame), projected, by adaLN-Zero."""

    def __init__(self, cfg):
        super().__init__()
        d, pc = cfg["denoiser"], cfg["perception"]
        W, H = d["width"], d["heads"]
        self.W, self.hd, self.K, self.window = W, W // H, d["memory_tokens"], d["temporal_window"]
        dims = (pc["periphery"]["token_dim"], pc["fovea"]["token_dim"], pc["lighting"]["dim"])
        self.inp = nn.ModuleList([nn.Linear(k, W) for k in dims])
        self.pos = nn.Parameter(torch.randn(N, W) * 0.02)
        self.kind = nn.Parameter(torch.randn(4, W) * 0.02)
        nf = d["cond_channels"]
        self.action = nn.Embedding(cfg["data"]["actions"], nf)
        self.cond_proj = nn.Sequential(nn.Linear(nf, W), nn.SiLU(), nn.Linear(W, W))
        self.blocks = nn.ModuleList([Block(W, H, d["mlp_hidden"], (i + 1) % d["temporal_every"] == 0) for i in range(d["layers"])])
        self.final_norm = nn.RMSNorm(W, elementwise_affine=False)
        self.final_mod = nn.Linear(W, 2 * W)
        self.out = nn.ModuleList([nn.Linear(W, k) for k in dims])
        for m in (self.final_mod, *self.out):
            nn.init.zeros_(m.weight), nn.init.zeros_(m.bias)
        hd = self.hd
        self.register_buffer("f_space", 1.0 / d["rope_theta_space"] ** (torch.arange(0, hd, 4)[: hd // 4].float() / hd))
        self.register_buffer("f_time", 1.0 / d["rope_theta_time"] ** (torch.arange(0, hd, 2).float() / hd))
        self.checkpoint = False
        self.spatial = d["spatial_rope"]                                 # AGENT.md decision 3 item 7: location bands
        assert 0 < self.spatial < self.hd // 2, "the location code's bands, beside time bands"
        self.register_buffer("phys", torch.cat([torch.arange(N), torch.arange(N + G, N + G + 1 + self.K)]), persistent=False)
        self.k_max = cfg["shortcut"]["k_max"]                            # Dreamer 4: discrete signal-level and step-size
        assert self.k_max >= 2 and self.k_max & (self.k_max - 1) == 0   # embeddings (nicklashansen/dreamer4 model.py:
        self.signal_embed = nn.Embedding(self.k_max + 1, nf)            # signal_embed k_max + 1, step_embed log2 + 1)
        self.step_embed = nn.Embedding(self.k_max.bit_length(), nf)
        self.record_read = nn.Sequential(nn.Linear(Record.size(cfg), W), nn.GELU(), nn.Linear(W, W))   # per cell; inert at
        nn.init.zeros_(self.record_read[2].weight), nn.init.zeros_(self.record_read[2].bias)            # the start
        self.place = PlaceMemory(cfg)                                    # its gates at zero: the start is the world without it

    def conds(self, code, prev_action):
        """The (physical, glimpse) conditionings from a pair of codes; one code conditions both groups."""
        return tuple(self.cond(z, prev_action) for z in (code if isinstance(code, tuple) else (code, code)))

    def cond(self, code: Tensor, prev_action: Tensor) -> Tensor:
        """code: shortcut_code's integer (signal index, step index); sum = concatenation then cond_proj's linear."""
        a = self.action(prev_action.clamp(min=0)) * (prev_action >= 0)[..., None]
        return self.cond_proj(self.signal_embed(code % (self.k_max + 1)) + self.step_embed(code // (self.k_max + 1)) + a)

    def embed(self, x, memory, fix: Tensor):
        """x = (p, g, v) [B, T, ...] -> tokens [B, T, n, W] and spatial RoPE angles. memory: M0.recall's pair, the memory
        tokens and each periphery cell's read of its spatial record, which is added to its token."""
        (p, g, v), (memory, record) = x, memory
        cells = window(fix)                                                  # [B, T, 9]
        pt = self.inp[0](p) + self.pos + self.kind[0]
        pt = pt + record.to(pt.dtype)
        tok = torch.cat([pt, self.inp[1](g) + self.pos[cells] + self.kind[1],
                         (self.inp[2](v) + self.kind[2]).unsqueeze(-2), memory + self.kind[3]], -2)
        allc = torch.arange(N, device=p.device).expand(*p.shape[:-2], N)
        idx = torch.cat([allc, cells], -1)
        ang = torch.cat([(idx % GRID)[..., None] * self.f_space, (idx // GRID)[..., None] * self.f_space], -1)
        ang = torch.cat([ang, ang.new_zeros(*ang.shape[:-2], 1 + self.K, ang.shape[-1])], -2)
        return tok, ang

    def head(self, h: Tensor, c):
        """Each output group read under its own conditioning."""
        (sp, cp), (sg, cg) = (self.final_mod(F.silu(z)).unsqueeze(2).chunk(2, -1) for z in c)
        h = self.final_norm(h)
        hp, hg = h * (1 + cp) + sp, h[:, :, N:N + G] * (1 + cg) + sg
        return self.out[0](hp[:, :, :N]), self.out[1](hg), self.out[2](hp[:, :, N + G])

    def time_angles(self, t, pos, fix=None, glimpse=False):
        """The temporal layers' rotary angles per token [B, T, n, hd / 2] for frame positions t ([T], or a scalar when
        streaming): 1D RoPE over frames, except the `spatial` slowest bands, which would be almost constant over the
        window: they carry the last `spatial` phases of the place memory's learned location code at the frame's position
        pos [B, T, 2], plus each cell's learned camera offset, zero off the world cells; glimpse tokens their cells' (fix
        [B, T, 2]), lighting and memory tokens zero (Codex, 20261214_spatial_motion/spatial.py). Tokens: every frame
        token; with glimpse the 9 glimpse tokens; with fix None the physical tokens (the look pass)."""
        B, T = pos.shape[:2]
        time = (t.float()[..., None] * self.f_time).expand(B, T, -1)
        n = G if glimpse else N + (G if fix is not None else 0) + 1 + self.K
        loc, s = self.place.location, self.spatial
        ids = window(fix) if glimpse else torch.arange(N, device=pos.device)
        space = (loc.phase(pos)[..., -s:].unsqueeze(-2) + loc.psi[ids][..., -s:]) * loc.world[ids][..., None]
        if not glimpse:
            fine = [space.gather(-2, window(fix)[..., None].expand(-1, -1, -1, s))] if fix is not None else []
            space = torch.cat([space, *fine, space.new_zeros(B, T, 1 + self.K, s)], -2)
        return torch.cat([time[:, :, None, :-s].expand(-1, -1, n, -1), space], -1)

    def forward(self, x, code, prev_action, memory, fix, episode, valid, pos, place=None, hidden=None, heard=None):
        """Chunked (training) form over T frames; returns the outputs x1_hat = (p, g, v). Temporal attention: a frame
        sees itself and the previous `window` frames of its own episode (valid ones). pos [B, T, 2]: the frames'
        positions (spatial RoPE). place: the place memory's reads, (layer, x) -> x (PlaceRun, or a teacher pass's
        PlaceReads; None: no reads). hidden: a list that receives the last block's tokens [B, T, NT + K, W] (the movement
        head's input). heard: a list that receives every layer's keys and values (Block.forward)."""
        tok, ang = self.embed(x, memory, fix)
        c = self.conds(code, prev_action)
        win = self._window(tok.shape[1], episode, valid, tok.device)
        ang_t = self.time_angles(torch.arange(tok.shape[1], device=tok.device), pos, fix)
        for i, blk in enumerate(self.blocks):
            a = (ang_t, win, None, self.phys) if blk.temporal else (ang, None, None, self.phys)
            hook = None if place is None else (lambda z, i=i: place(i, z))
            if self.checkpoint and self.training and torch.is_grad_enabled():
                tok = checkpoint(lambda z, b=blk, a=a, h=hook: b(z, c, *a, place=h)[0], tok, use_reentrant=False, preserve_rng_state=False)
            else:
                tok = blk(tok, c, *a, place=hook, heard=heard)[0]
        if hidden is not None:
            hidden.append(tok)
        return self.head(tok, c)

    def _window(self, T, episode, valid, device):
        """The chunked temporal rule: (frame index per window slot [T, w + 1] oldest first, allowed [B, T, w + 1])."""
        t = torch.arange(T, device=device)
        lag = t[:, None] - t[None, :]
        ok = (lag >= 0) & (lag <= self.window) & (episode[:, :, None] == episode[:, None, :]) & valid[:, None, :]
        allowed = ok | torch.eye(T, dtype=torch.bool, device=device)
        idx = t[:, None] - torch.arange(self.window, -1, -1, device=device)   # the rule per window slot, oldest first
        return idx.clamp(min=0), (idx >= 0) & allowed.gather(2, idx.clamp(min=0).expand(len(allowed), -1, -1))

    def step(self, x, code, prev_action, memory, fix, cache: dict, pos, keep=None, place=None, heard=None):
        """Streaming form for one frame per stream (T = 1) at frame position cache["t"]; cache["kv"] holds, per temporal
        layer, the keys / values of the previous <= `window` committed frames. pos [B, 1, 2]: the frame's position
        (spatial RoPE). Returns (outputs, kv of this frame); commit() appends them. With a list `keep`: every layer's
        keys / values of this frame (spatial: the physical tokens'), in block order, for glimpse_step. place: the frame's
        place memory (PlaceStream). heard: as in forward."""
        tok, ang = self.embed(x, memory, fix)
        c = self.conds(code, prev_action)
        ang_t = self.time_angles(torch.tensor(float(cache["t"]), device=tok.device), pos, fix)
        new, i = [], 0
        for n, blk in enumerate(self.blocks):
            hook = None if place is None else (lambda z, n=n: place(n, z))
            if blk.temporal:
                tok, kv = blk(tok, c, ang_t, None, cache["kv"][i], self.phys, place=hook, heard=heard)
                new.append(kv)
                if keep is not None:
                    keep.append(kv)
                i += 1
            else:
                tok, pkv = blk(tok, c, ang, None, None, self.phys, place=hook, heard=heard)
                if keep is not None:
                    keep.append(pkv)
        return self.head(tok, c), new

    def glimpse_step(self, g, code, prev_action, fix, cache: dict, kept, pos):
        """The glimpse tokens alone: the physical tokens never read them, so with the physical inputs and level held (the
        cascade's stage 2) their per-layer keys / values are those `kept` by one step(). Returns the glimpse output;
        equal to step()'s at the same inputs."""
        cells = window(fix)
        tok = self.inp[1](g) + self.pos[cells] + self.kind[1]
        ang = torch.cat([(cells % GRID)[..., None] * self.f_space, (cells // GRID)[..., None] * self.f_space], -1)
        c = self.cond(code, prev_action)
        ang_t = self.time_angles(torch.tensor(float(cache["t"]), device=tok.device), pos, fix, glimpse=True)
        i = j = 0
        for blk in self.blocks:
            if blk.temporal:
                tok, i, j = blk(tok, c, ang_t, None, cache["kv"][i], pkv=kept[j])[0], i + 1, j + 1
            else:
                tok, j = blk(tok, c, ang, pkv=kept[j])[0], j + 1
        shift, scale = self.final_mod(F.silu(c)).unsqueeze(2).chunk(2, -1)
        return self.out[1](self.final_norm(tok) * (1 + scale) + shift)

    def new_cache(self):
        return {"t": 0, "kv": [(None, None) for b in self.blocks if b.temporal]}

    def commit(self, cache: dict, new) -> dict:
        kv = []
        for (k0, v0), (k, v) in zip(cache["kv"], new):                  # [B, frames, H, n, hd]: every token of a frame
            k, v = (k, v) if k0 is None else (torch.cat([k0, k], 1), torch.cat([v0, v], 1))
            kv.append((k[:, -self.window:], v[:, -self.window:]))
        return {"t": cache["t"] + 1, "kv": kv}


# ---- the memory (AGENT.md decision 6; EYE_AND_MEMORY.md): one append-only store of what the agent's organs delivered, a row per frame, and how
# the denoiser asks it: each world cell finds the sightings of its own spot by the learned location code (Codex, 20261221_memory_runtime), and asks
# them in the way every asker does (asking.py). Mamba asks the same rows (Recollection, above), and so does the motor (motor.py). ----

NT = N + G + 1                    # percept tokens per frame (the belief's memory tokens follow them)


class Location(nn.Module):
    """Stage A's learned location code (20261125_place_memory), frozen. A frame's phases are W x of its integrated sensed
    motion x; a sighting (a frame's world cell) adds the cell's learned camera offset psi; two sightings match by the
    mean cosine of their phase differences. `world`: the camera calibration's world cells. calibrate() reads the code's
    own matches into an integer address per sighting, so a cell of the world finds its sightings by equality."""

    def __init__(self, phases):
        super().__init__()
        self.register_buffer("W", torch.zeros(phases, 2))
        self.register_buffer("psi", torch.zeros(N, phases))
        self.register_buffer("world", torch.zeros(N, dtype=torch.bool))
        self.register_buffer("offset", torch.zeros(N, 2, dtype=torch.long))   # a sighting's address = position + offset
        self.register_buffer("slot", torch.full((N,), -1, dtype=torch.int32))   # each cell's index among the world cells
        self.register_buffer("sim", torch.zeros(N, N))                  # the match of a (source, reading) pair of cells

    def phase(self, pos: Tensor) -> Tensor:
        with torch.autocast(pos.device.type, enabled=False):
            return pos.float() @ self.W.T

    def sightings(self, th: Tensor) -> Tensor:
        """Phases [..., PH] -> each world cell's code as (cos, sin) [..., world cells, 2 PH]."""
        loc = th[..., None, :] + self.psi[self.world]
        return torch.cat([loc.cos(), loc.sin()], -1)

    @torch.no_grad()
    def calibrate(self, null):
        """Two cells show one place at the displacement where their codes match best; every pair must match above the
        no-match score there, at no other displacement on the screen, and the pairs must agree on one offset per cell."""
        cells, step = self.world.nonzero()[:, 0], torch.arange(1 - GRID, GRID, device=self.W.device)
        moves = torch.cartesian_prod(step, step)
        code = self.sightings(self.phase(moves))
        score = code[(moves == 0).all(-1)][0] @ code.transpose(1, 2) / self.W.shape[0]       # [moves, reading, source]
        best, at = score.max(0)
        offset = moves[at[:, 0]]                                         # relative to the first world cell
        if (score > null).sum() != len(cells) ** 2 or (moves[at] != offset[:, None] - offset[None]).any():
            raise ValueError("The location code does not give every pair of world cells one displacement")
        self.offset[cells], self.slot[cells] = offset, torch.arange(len(cells), dtype=torch.int32, device=cells.device)
        self.sim[cells[:, None], cells[None]] = best.T


class PlaceStore:
    """The experience store of n streams, a row per frame, append-only. What each organ delivered at that moment, in its own code: the look of every world cell, the
    sharp look where the eye was (`at`: at which cells), and the codes of the whole moment, side by side, with which of them are `there`; and what the denoiser wrote:
    one value per world cell and writing layer, and the write's log quality. The key (asking.Fields) is made from the codes: `key` for each cell, `kin` for the moment.
    The facts of the frame: position, life, world and, by its place in the row order, time. The streams share the cursor t; the first `blank` rows stand for the frames
    before a stream."""
    ROWS = {"look": 0, "sharp": 0, "at": -1, "codes": 0, "there": 0, "quality": 0, "pos": 0, "world": -1, "life": -1}
    key = kin = None                                                     # made from the codes, with the views as they are now, for whoever is about to ask (rekey)

    def __init__(self, mem, n, capacity, device, blank=0):
        loc = mem.location
        self.slots = loc.world.nonzero()[:, 0]
        S, half = len(self.slots), dict(device=device, dtype=torch.float16)
        assert S and bool((loc.slot >= 0).any()), "the location code is not calibrated (train.set_location)"
        self.offset, self.slot, self.window = loc.offset[self.slots], loc.slot, mem.window
        far = (self.offset[:, None] - self.offset).float().square().sum(-1)   # how far the body has moved between two sightings of one spot: by the two cells
        self.lie = torch.stack([torch.exp(-far / (4 * s * s)) for s in mem.near], -1)   # [cell then, cell now, scales]
        f = mem.fields
        self.look, self.sharp = torch.zeros(n, capacity, S, f.things["look"], **half), torch.zeros(n, capacity, G, f.things["sharp"], **half)
        self.at = torch.full((n, capacity, G), -1, dtype=torch.int16, device=device)
        self.codes = torch.zeros(n, capacity, sum(f.moments.values()), **half)
        self.there = torch.zeros(n, capacity, len(f.moments), dtype=torch.bool, device=device)
        self.value = torch.zeros(len(mem.phi_v), n, capacity, S, mem.c, **half)
        self.quality = torch.zeros(n, capacity, device=device)
        self.pos = torch.zeros(n, capacity, 2, dtype=torch.long, device=device)
        self.world, self.life = (torch.full((n, capacity), -1, dtype=torch.long, device=device) for _ in range(2))
        self.t = blank

    def lanes(self, rows: slice):
        """The streams `rows` alone: views, written through."""
        z = copy.copy(self)
        for k in self.ROWS:
            setattr(z, k, getattr(self, k)[rows])
        z.value = self.value[:, rows]
        if self.key is not None:
            z.key, z.kin = self.key[rows], self.kin[rows]
        return z

    def clone(self, capacity=None):
        """A copy of its own, with room for `capacity` rows."""
        z, t = copy.copy(self), self.t
        extra = (capacity or self.world.shape[1]) - t
        grow = lambda x, dim, fill: torch.cat([x.narrow(dim, 0, t), x.new_full((*x.shape[:dim], extra, *x.shape[dim + 1:]), fill)], dim)
        for k, fill in self.ROWS.items():
            setattr(z, k, grow(getattr(self, k), 1, fill))
        z.value, z.key, z.kin = grow(self.value, 2, 0), None, None
        return z

    def append(self, at: slice, P, pos, world, life, codes, there):
        """The frames at rows `at`: their facts, and what each organ delivered (no sharp look: P.g None). Their values and quality follow, layer by layer, in the pass."""
        half = lambda x: x.detach().to(self.look.dtype)
        self.pos[:, at], self.world[:, at], self.life[:, at] = pos, world, life
        self.look[:, at], self.codes[:, at], self.there[:, at] = half(P.p[:, :, self.slots]), half(codes), there
        if P.g is not None:
            self.sharp[:, at], self.at[:, at] = half(P.g), self.slot[window(P.fix)].to(self.at.dtype)

    @torch.no_grad()
    def rekey(self, fields, stop, start=0, piece=512):
        """The key of the rows from `start` (0: all are made anew) to before `stop`, from their codes and the views as they are now."""
        (n, cap, S, _), half = self.look.shape, dict(device=self.look.device, dtype=self.look.dtype)
        if not start or self.key is None:
            self.key, self.kin, start = torch.zeros(n, cap, S, fields.T, **half), torch.zeros(n, cap, fields.M, **half), 0
        for a in range(start, stop, piece):
            s = slice(a, min(a + piece, stop))
            self.key[:, s] = fields.thing(self.look[:, s], self.sharp[:, s], self.at[:, s].long()).to(self.key.dtype)
            self.kin[:, s] = fields.moment(*self.split(fields, s)).to(self.kin.dtype)

    def split(self, fields, s):
        """The codes of the whole moments at rows s, organ by organ, and where each is there."""
        parts = self.codes[:, s].split(list(fields.moments.values()), -1)
        return dict(zip(fields.moments, parts)), {n: self.there[:, s, i] for i, n in enumerate(fields.moments)}

    @torch.no_grad()
    def compact(self, prefix):
        """Drop what nothing can read again: every row before the world of the next chunk's first context frame. Each
        stream's rows move together, so ages (row differences) hold."""
        t = self.t
        start = (self.world[:, :t] == self.world[:, t - prefix, None]).int().argmax(1)
        self.t = int((t - start).max())
        for i, a in enumerate(start.tolist()):
            to = slice(self.t - (t - a), self.t)
            for k, fill in self.ROWS.items():
                x = getattr(self, k)[i]
                x[to] = x[a:t].clone()
                x[:to.start] = fill
            self.value[:, i, to] = self.value[:, i, a:t].clone()

    def room(self, steps, prefix):
        """Before a chunk of `steps` new frames."""
        if self.t + steps > self.world.shape[1]:
            self.compact(prefix)
            if self.t + steps > self.world.shape[1]:
                raise ValueError(f"A world of {self.t} rows and {steps} new frames exceed the store's {self.world.shape[1]}")

    def state(self, prefix):
        self.compact(prefix)
        return {**{k: getattr(self, k)[:, :self.t].cpu() for k in self.ROWS}, "value": self.value[:, :, :self.t].cpu()}

    def load(self, state):
        self.t = state["world"].shape[1]
        for k in state.keys() - {"value"}:
            getattr(self, k)[:, :self.t] = state[k].to(self.world.device)
        self.value[:, :, :self.t] = state["value"].to(self.world.device)

    @torch.no_grad()
    def candidates(self, lane, row, pos, world, life, stop):
        """Every sighting that the frames [F] (their stream, row and facts; world -1: no frame) may read, of the rows
        before `stop`: those of the same cell of the same world, of an earlier life or older than the denoiser's window.
        Returns Recall's (src, where, spans, how two views lie to each other)."""
        n, cap, S, R = *self.world.shape, len(self.slots), 1 << 12       # an address within +-2047 cells
        dev = row.device

        def place(w, x, i):                                              # one id per (world, address, stream)
            x = x[..., None, :] + self.offset + R // 2
            return ((w[..., None] * R + x[..., 0]) * R + x[..., 1]) * n + i
        ids = place(self.world[:, :stop], self.pos[:, :stop], torch.arange(n, device=dev)[:, None, None])
        ids, src = (ids * cap + torch.arange(stop, device=dev)[:, None]).flatten().sort()
        src = src + src // (stop * S) * (cap - stop) * S if stop else src
        seen = ((self.life[lane, :stop] == life[:, None]) & (torch.arange(stop, device=dev) < row[:, None])).sum(1)
        want = place(world, pos, lane[:, None]) * cap
        start = torch.searchsorted(ids, want)
        end = torch.searchsorted(ids, want + (row - seen.clamp(max=self.window))[:, None])
        spans = torch.stack([start, (end - start) * (world >= 0)[:, None]], -1).view(-1, 2)
        return src.int(), (lane * cap + row).int(), spans.int().contiguous(), self.lie


class PlaceMemory(nn.Module):
    """What the denoiser writes and how it asks (EYE_AND_MEMORY.md, One way of asking). Written: at the first of each pair of layers, a value per world cell, the pass's own
    coarse token plus the glimpse's at its cell (the one-pass writer). Asked: at the same layers, each world cell's token asks the sightings of its own spot, in the way
    every asker does (asking.py): its state says what each part of the question holds, how much each counts, how sharp the choice is and how much recency matters; a few
    questions share the contents and differ in the rest. It is told what comes back in its own contents, and how strong and how old the match was. Both layers of the pair
    add it through their own read-in and per-channel gate, started at zero."""

    def __init__(self, cfg):
        super().__init__()
        m, d, pc, sc = cfg["memory"], cfg["denoiser"], cfg["perception"], cfg["shortcut"]
        a, W, p, g = m["asking"], d["width"], pc["periphery"]["token_dim"], pc["fovea"]["token_dim"]
        assert d["layers"] % m["stores"] == 0
        self.window, self.c = d["temporal_window"], m["value_channels"]
        self.share, self.actions = d["layers"] // m["stores"], cfg["data"]["actions"]   # layers per read
        self.context = math.log(sc["ramp"][0] * sc["context_signal"] / sc["k_max"] + sc["ramp"][1])   # life's quality
        self.location = Location(m["phases"])
        self.phi_v = nn.ModuleList([nn.Linear(W, self.c) for _ in range(m["stores"])])
        self.fields = AS.Fields(dict(look=p, sharp=g),                   # an organ delivers a field (organs)
                                dict(light=pc["lighting"]["dim"], moved=2, command=self.actions + 1, told=(N - m["cells"]) * p, belief=cfg["belief"]["width"],
                                     came=2, surprised=cfg["heads"]["reward"]["bins"] + 1, executed=self.actions + 1), a)
        self.question = AS.Question(W, self.fields.sizes(), a["world"]["heads"], a["world"], one=True, empty=False)
        self.H, self.pairs = a["world"]["heads"], len(a["world"]["near"])
        self.lie = nn.Parameter(torch.zeros(W, self.H * self.pairs))     # how much it matters how the two views lie to each other, from zero
        self.tell = nn.Parameter(torch.zeros(m["stores"], 2 * self.H, self.c))   # how strong the match was and how old, from zero
        self.near = a["world"]["near"]
        self.output = nn.Parameter(torch.eye(self.c).repeat(m["stores"], self.H, 1, 1) / self.H)   # the questions' mean
        self.read_in = nn.ModuleList([nn.Linear(self.c, W, bias=False) for _ in range(d["layers"])])
        self.gate = nn.ParameterList([nn.Parameter(torch.zeros(W)) for _ in range(d["layers"])])

    def store(self, n, capacity, device, blank=0):
        return PlaceStore(self, n, capacity, device, blank)

    def organs(self, P: Percept, c: dict, prefix, belief, surprise):
        """What each organ delivered of the whole moment at the chunk's new frames [B, T, sizes], and which are there [B, T, fields]. belief [B, T, W]: Mamba's state once it
        has taken the frame in; surprise [B, T, bins + 1]: what came with each frame, less what was expected (Outcome.surprise). What came of a moment (the reward and the ending
        of its step), how that surprised, and the command that was carried out arrive with the next frame of its life: the chunk's last one waits (settle). `command` is the one that
        led to the moment. Nobody finds there the reward of the frame it is foreseeing: the denoiser asks only what is older than its window, or of an earlier life; Mamba, what is
        older than the frames computed with its own."""
        s, first = slice(prefix, None), c["first"]
        B, T = belief.shape[:2]
        next_ = lambda x: F.pad(x[:, prefix + 1:].float(), (0, 1))
        come = torch.stack([SYMLOG(next_(c["reward"])), next_(c["terminated"])], -1)
        codes = dict(light=P.v, moved=(c["position"][:, s] - c["position"][:, prefix - 1:-1]) * ~first[:, s, None],
                     command=F.one_hot(c["prev_action"][:, s] + 1, self.actions + 1),
                     told=P.p[:, :, ~self.location.world].flatten(2), belief=belief, came=come, surprised=F.pad(surprise[:, 1:], (0, 0, 0, 1)),
                     executed=F.pad(F.one_hot(c["prev_action"][:, prefix + 1:] + 1, self.actions + 1), (0, 0, 0, 1)))
        there = {n: c["valid"][:, s] for n in codes}
        for n in self.fields.NEXT:
            there[n] = F.pad(c["valid"][:, s][:, 1:] & ~first[:, prefix + 1:], (0, 1))
        there = {n: v & self.fields.on[i] for i, (n, v) in enumerate(there.items())}
        assert list(codes) == list(self.fields.moments)
        return {n: v.detach().float() for n, v in codes.items()}, there

    def value(self, s, h, fix, slots):
        """Hidden states [B, T, >= N + G, W] -> each world cell's value [B, T, S, c]: phi_V of its token, each glimpse
        token's added at its cell."""
        v = self.phi_v[s](h[:, :, :N + G])
        v = v[:, :, :N].scatter_add(2, window(fix)[..., None].expand(-1, -1, -1, self.c), v[:, :, N:])
        return v[:, :, slots]

    def ask(self, x):
        """The states x [Q, W] of the asking cells -> what their questions hold, and how much each part, recency, "nothing" and the lie of the two views count.
        On CUDA in one go (asking.Form); the steps written out are its reference, and serve whoever listens to the question (a forward hook)."""
        q, wide = self.question, 1 << (self.pairs + 1).bit_length()      # (room for what the asker is told; a power of two for the kernel)
        if FU.ENABLED and x.is_cuda and len(x) and not q._forward_hooks:
            with torch.autocast("cuda", enabled=False):
                weight = torch.cat([q.wish.weight, q.lean.weight, q.sharp.weight, q.fresh.weight, q.none.weight, self.lie.T])
                base = torch.cat([z.flatten() for z in (q.lean0, q.sharp0, q.fresh0, q.none0)])
                return AS.Form.apply(x.float(), q.norm.weight, weight, base, self.fields.there(), q.runs, self.pairs, wide)
        y, count, fresh, none = (z.squeeze(1) for z in self.question(x[:, None], self.fields.there()))
        with torch.autocast("cuda", enabled=False):
            lie = (self.question.norm(x.float()) @ self.lie).unflatten(-1, (self.H, self.pairs))
        return y, count, fresh, none, F.pad(lie, (0, wide - self.pairs))

    def hear(self, y, seen, s):
        """What the questions brought back y [Q, H, c], and the average of how the views lie, of 1 and of the log age under the same weights: -> one read [Q, c]."""
        r = torch.einsum("qhj,hkj->qk", y, self.output[s])
        return r + torch.cat([seen[..., self.pairs], seen[..., self.pairs + 1] / 8], -1) @ self.tell[s]

    def read(self, s, x, store: PlaceStore, index, *fresh):
        """The frames x [B, T, n, W] at read s: every world cell's read [B, T, S, c] of its sightings `index`; fresh: the
        chunk's own keys and values, attached."""
        ask = self.ask(x[:, :, store.slots].flatten(0, 2))
        with torch.autocast(x.device.type, enabled=False):
            y, seen = AS.Recall.apply(*ask, store.key.flatten(0, 2), store.kin.flatten(0, 1), store.value[s].flatten(0, 2), *index, store.quality.flatten(),
                                      len(self.fields.things) * self.fields.views, x.shape[1], *fresh)
            if self.tally is not None:
                self.tally.append((s, *(q.detach() for q in ask), seen))
            y = checkpoint(self.hear, y, seen, s, use_reentrant=False, preserve_rng_state=False) if torch.is_grad_enabled() else self.hear(y, seen, s)   # (made again, not kept)
        return y.view(*x.shape[:2], len(store.slots), self.c)
    tally = None                                                         # a list that receives every read's questions, when someone wants to look at them

    def inject(self, i, x, r):
        """x <- x + gamma (.) W_out r at layer i, on the world cells' coarse tokens."""
        r, slot = self.read_in[i](r), self.location.slot
        if FU.bf16_autocast(x) and x.dtype == torch.float32 and x.is_contiguous() and r.dtype == torch.bfloat16:
            return FU.Inject.apply(x, r.contiguous(), self.gate[i], slot)
        add = (r * self.gate[i])[:, :, slot.clamp(min=0).long()] * (slot >= 0)[:, None]
        return torch.cat([x[:, :, :N] + add.to(x.dtype), x[:, :, N:]], 2)

    def file(self, store: PlaceStore, P: Percept, c: dict, prefix, belief, surprise):
        """The new frames of a chunk c of the store's streams (data.gather's fields [B, L]; the first `prefix` frames context only, already stored), whose percepts are P, take the
        rows from store.t on: their facts, and what each organ delivered (organs, whose answer it returns). The caller advances store.t."""
        codes, there = self.organs(P, c, prefix, belief, surprise)
        store.append(slice(store.t, store.t + belief.shape[1]), P, c["position"][:, prefix:], c["world"].masked_fill(~c["valid"], -1)[:, prefix:], c["episode"][:, prefix:],
                     torch.cat(list(codes.values()), -1), torch.stack(list(there.values()), -1))
        return codes, there

    @torch.no_grad()
    def settle(self, store: PlaceStore, c: dict, at, surprise):
        """What came of the last stored moment, the command carried out there and how it surprised [B, bins + 1] arrive with frame `at` of c, the first that isn't stored yet."""
        t, f = store.t, self.fields
        told = dict(came=torch.stack([SYMLOG(c["reward"][:, at].float()), c["terminated"][:, at].float()], -1), surprised=surprise,
                    executed=F.one_hot(c["prev_action"][:, at] + 1, self.actions + 1))
        goes_on = c["valid"][:, at - 1] & c["valid"][:, at] & ~c["first"][:, at]
        for i, (n, first) in enumerate(zip(f.moments, itertools.accumulate((0, *f.moments.values())))):
            if n in f.NEXT:
                store.codes[:, t - 1, first:first + f.moments[n]], store.there[:, t - 1, i] = told[n].to(store.codes.dtype), goes_on & f.on[i]

    def run(self, store: PlaceStore, P: Percept, c: dict, prefix, belief, surprise):
        """The chunk is filed, its frames' keys attached (the views learn from them); -> the pass that will write their values and read (PlaceRun). The caller advances store.t once
        every stream's rows are written."""
        t, new, f = store.t, c["valid"].shape[1] - prefix, self.fields
        codes, there = self.file(store, P, c, prefix, belief, surprise)
        look, sharp = P.p.detach()[:, :, store.slots], P.g.detach()
        f.observe("look", look), f.observe("sharp", sharp)
        for n in codes:
            f.observe(n, codes[n], there[n])
        store.rekey(f, t)
        key = f.thing(look, sharp, store.at[:, t:t + new].long()), f.moment(codes, there)
        store.key[:, t:t + new], store.kin[:, t:t + new] = (k.detach().to(store.key.dtype) for k in key)
        row = torch.arange(t - prefix, t + new, device=look.device).expand_as(c["world"])
        lane = torch.arange(len(row), device=look.device)[:, None].expand_as(row)
        return PlaceRun(self, store, lane, row, c["position"], c["world"].masked_fill(~c["valid"], -1), c["episode"], t + new, c["fixation"], key)


class PlaceReads:
    """The reads [B, T, S, c] per pair of layers that each layer adds through its own read-in."""
    scale = None

    def __init__(self, mem, reads):
        self.mem, self.reads = mem, reads

    def __call__(self, i, x):
        return self.mem.inject(i, x, self.reads[i // self.mem.share])

    def teacher(self, rows):
        """The bootstrap teacher passes' reads: these rows', detached."""
        return PlaceReads(self.mem, {s: r[rows].detach() for s, r in self.reads.items()})


class PlaceRun(PlaceReads):
    """One pass over frames [B, T] of the store's streams (their stream `lane`, row and facts): each read is made once,
    from that pass's hidden states, outside any activation-checkpoint replay. With `key`, the last frames are the chunk's
    new ones, written by the same pass before they are read; `scale` [B, T] is then the pass's signal ramp, stored as the
    values' quality (None: a pass in its context role)."""

    def __init__(self, mem, store, lane, row, pos, world, life, stop, fix=None, key=None):
        super().__init__(mem, {})
        self.store, self.fix, self.key = store, fix, key
        self.index = store.candidates(*(z.flatten(0, 1) for z in (lane, row, pos, world, life)), stop)

    def __call__(self, i, x):
        s = i // self.mem.share
        if s not in self.reads:
            with torch.autograd.graph.saved_tensors_hooks(torch.Tensor.detach, lambda t: t):
                fresh = () if self.key is None else self.write(s, x.detach())
                self.reads[s] = self.mem.read(s, x, self.store, self.index, *fresh)
        return super().__call__(i, x)

    def write(self, s, x):
        new, st = self.key[0].shape[1], self.store
        at, v = slice(st.t, st.t + new), self.mem.value(s, x[:, -new:], self.fix[:, -new:], st.slots).to(st.value.dtype)
        st.value[s][:, at] = v.detach()
        if s == 0:
            st.quality[:, at] = self.mem.context if self.scale is None else self.scale[:, -new:].log()
        return (*self.key, v) if torch.is_grad_enabled() else ()


class PlaceStream(PlaceReads):
    """Live or dreamed streams, one frame at a time: read() places the frame, every denoiser pass then makes its own reads from its hidden states, and the context pass (context_pass)
    files the frame's row, with Mamba's state once it has taken the frame in. What came of it, and the command carried out there, join with the next frame (settle, before its read).
    fork(): the same past, copied on its first write (a dream never changes the real entries). pick(): the same frame of chosen streams, read only."""

    def __init__(self, mem, n, device, capacity=256):
        super().__init__(mem, {})
        self.rows, self.owned, self.whole, self.capture = mem.store(n, capacity, device), True, True, None
        self.lane = torch.arange(n, device=device)

    def fork(self):
        z = copy.copy(self)
        z.rows, z.owned, z.reads = copy.copy(self.rows), False, {}
        return z

    def mine(self):
        """The rows, before a write: its own, with room for one more, and their keys."""
        t = self.rows.t
        if not self.owned or t == self.rows.world.shape[1]:
            self.rows, self.owned = self.rows.clone(t + 256), True
        return self.rows

    @torch.no_grad()
    def settle(self, reward, terminated, command, surprise):
        """A new frame is there: the reward and the ending [n, 1] that came with it, the command that led to it, and the surprise [n, 1, bins + 1]."""
        if self.rows.t:
            st, here, ok = self.mine(), self.lane[:, None].expand(-1, 2), torch.ones(len(self.lane), 2, dtype=torch.bool, device=self.lane.device)
            now = dict(reward=reward.expand(here.shape), terminated=terminated.expand(here.shape), prev_action=command.expand(here.shape), valid=ok, first=command.expand(here.shape) < 0)
            self.mem.settle(st, now, 1, surprise[:, 0])
            st.rekey(self.mem.fields, st.t, st.t - 1)

    def read(self, pos, life, world=None):
        """The frame's position [n, 1, 2], life and world [n, 1] (None: each life its own world)."""
        world, st = life if world is None else world, self.rows
        if st.key is None:
            st.rekey(self.mem.fields, st.t)
        self.frame, self.reads = (pos, life, world), {}
        self.index = st.candidates(self.lane, torch.full_like(self.lane, st.t), pos[:, 0], world[:, 0], life[:, 0], st.t)

    def pick(self, ix):
        z = self.fork()
        src, where, spans, lie = self.index
        z.lane, z.frame, z.whole = self.lane[ix], tuple(f[ix] for f in self.frame), False
        z.index = src, where[ix].contiguous(), spans.view(len(where), -1, 2)[ix].flatten(0, 1).contiguous(), lie
        return z

    def __call__(self, i, x):
        if i % self.mem.share == 0:
            if self.capture is not None:
                self.capture.append(x[:, :, :N + G])
            self.reads[i // self.mem.share] = self.mem.read(i // self.mem.share, x, self.rows, self.index)
        return super().__call__(i, x)

    @torch.no_grad()
    def commit(self, P: Percept, prev_action, belief):
        """This frame's row, its values from the context pass's hidden states."""
        assert self.whole, "picked streams only read"
        st, mem, (pos, life, world) = self.mine(), self.mem, self.frame
        t, two = st.t, lambda old, new: torch.cat([old, new], 1)
        goes_on = st.life[:, t - 1:t] == life if t else torch.zeros_like(life, dtype=torch.bool)
        c = dict(position=two(st.pos[:, t - 1:t] if t else pos, pos), first=two(~goes_on, ~goes_on), prev_action=two(prev_action, prev_action), world=two(world, world),
                 episode=two(life, life), valid=torch.ones_like(two(life, life), dtype=torch.bool), reward=two(life, life) * 0., terminated=two(life, life) < 0)
        mem.file(st, P, c, 1, belief, belief.new_zeros(*belief.shape[:2], mem.fields.moments["surprised"]))
        for s, h in enumerate(self.capture):
            st.value[s][:, t:t + 1] = mem.value(s, h, P.fix, st.slots).to(st.value.dtype)
        st.quality[:, t:t + 1], st.t, self.capture = mem.context, t + 1, None
        st.rekey(mem.fields, t + 1, t)


@torch.no_grad()
def place_context(den: Denoiser, x, prev_action, memory, fix, episode, valid, pos, run: PlaceRun, cfg, gen=None, heard=None):
    """A chunk in its context role through the place memory (as in life and dreams): one fresh draw to the context signal
    level, labelled at the finest step, writes the chunk's values. Returns run. heard: as in Denoiser.forward."""
    k, tc = den.k_max, cfg["shortcut"]["context_signal"]
    zc = tuple(z.to(a.dtype) for z, a in zip(context_noise(tuple(a.float() for a in x), tc / k, gen), x))
    code = torch.full(tuple(valid.shape), shortcut_code(tc, k.bit_length() - 1, k), device=valid.device, dtype=torch.long)
    den(zc, code, prev_action, memory, fix, episode, valid, pos, run, heard=heard)
    return run


# ---- shortcut forcing: Dreamer 4 (2509.24527) eq. 6-8 and section 3.2, as implemented by both public
# reimplementations (nicklashansen/dreamer4 train_dynamics.py: dynamics_pretrain_loss, sample_one_timestep_packed;
# edwhu/dreamer4-jax scripts/train_dynamics.py). Signal level tau in [0, 1) on the grid of a step size d = 2^-e:
# z_tau = (1 - tau) z0 + tau x1 (z0 ~ N(0, I), tau = 0 pure noise); the network predicts x1 (x-prediction) from z_tau,
# conditioned on the signal index tau k_max and the step index e (e_max = log2 k_max: the finest step d_min). ----

def _bcast(c: Tensor, x: Tensor) -> Tensor:
    return c.reshape(*c.shape, *([1] * (x.ndim - c.ndim)))


def _parts(pair):
    """A (physical, glimpse) pair -> the value of each percept part (p, g, v)."""
    return pair[0], pair[1], pair[0]


def shortcut_code(signal, step, k_max):
    """(signal index 0..k_max, step index 0..log2 k_max) -> the integer code Denoiser.cond reads."""
    return step * (k_max + 1) + signal


def shortcut_levels(shape, k_max, bootstrap, device, gen=None):
    """Per frame: the step index (finest on flow rows; uniform over the coarser ones on bootstrap rows, `bootstrap` [B]
    bool) and a signal index on that step's grid (j uniform in 0..2^e - 1, tau = j / 2^e, index j k_max / 2^e)."""
    e_max = k_max.bit_length() - 1
    coarse = torch.randint(0, e_max, shape, device=device, generator=gen)
    e = torch.where(bootstrap.reshape(-1, *([1] * (len(shape) - 1))), coarse, torch.full_like(coarse, e_max))
    K = 2 ** e
    j = (torch.rand(shape, device=device, generator=gen) * K).floor().long()
    return j * (k_max // K), e


def shortcut_loss(den: Denoiser, x0, prev_action, memory, fix, episode, valid, pos, sc, bootstrap, start, levels=None,
                  noise=None, place=None, hidden=None):
    """G1, shortcut forcing, per frame [B, T] (mean over each frame's percept scalars, every scalar equal; ramp
    weight w(tau) = 0.9 tau + 0.1 per element at its group's level). Rows `bootstrap` [B] bool train the self-consistency
    (bootstrap) term at a coarser step, the others the flow term at the finest step; before the bootstrap start (start
    False) the bootstrap rows contribute 0, as in both reimplementations. Physical (p, v) and glimpse levels are drawn
    independently (decision 1). pos: the frames' positions (spatial RoPE). levels / noise (the monitor, tests): ((signal,
    step) per group, z0 per part). place: the chunk's PlaceRun, written by this pass with each frame's physical ramp
    weight as the quality of what it stores (the one-pass writer); the bootstrap teacher passes add the same reads,
    detached.
    hidden: a list that receives the scored pass's last-block tokens and each frame's physical ramp weight [B, T] (the
    movement head's input; the teacher passes add nothing)."""
    k = sc["k_max"]
    B, T = x0[0].shape[:2]
    levels = levels or [shortcut_levels((B, T), k, bootstrap, x0[0].device) for _ in range(2)]
    noise = noise or tuple(torch.randn_like(t) for t in x0)
    tau = [s.float() / k for s in _parts(tuple(l[0] for l in levels))]
    code = lambda s_, e_: tuple(shortcut_code(a, b, k) for a, b in zip(s_, e_))
    zt = tuple((1 - _bcast(t, x)) * n + _bcast(t, x) * x for x, n, t in zip(x0, noise, tau))
    w = [sc["ramp"][0] * t + sc["ramp"][1] for t in tau]
    if place is not None:
        place.scale = w[0]
    out = den(zt, code(*zip(*levels)), prev_action, memory, fix, episode, valid, pos, place, hidden)
    if hidden is not None:
        hidden.append(w[0])
    per_frame = lambda terms: sum(e.flatten(2).sum(-1) for e in terms) / sum(t[0, 0].numel() for t in x0)
    flow = per_frame([_bcast(wt, x) * (o.float() - x) ** 2 for o, x, wt in zip(out, x0, w)])
    loss = torch.where(bootstrap[:, None], torch.zeros_like(flow), flow)
    if start and bootstrap.any():
        r = bootstrap
        sub = lambda a: a[r]
        zr, tr, wr = tuple(sub(z).float() for z in zt), [sub(t) for t in tau], [sub(t) for t in w]
        half = [(sub(l[0]), sub(l[1]) + 1) for l in levels]               # d / 2: the next finer step
        plus = [(s_ + k // 2 ** e_, e_) for s_, e_ in half]                # tau + d / 2 on that grid
        args = (sub(prev_action), tuple(sub(m).detach() for m in memory), sub(fix), sub(episode), sub(valid), sub(pos),
                None if place is None else place.teacher(r))
        with torch.no_grad():
            h1 = den(tuple(z.to(t.dtype) for z, t in zip(zr, zt)), code(*zip(*half)), *args)
            b1 = tuple((h.float() - z) / _bcast(1 - t, z) for h, z, t in zip(h1, zr, tr))
            dh = _parts(tuple(2.0 ** -(l[1].float()) for l in half))     # d / 2 per part
            z1 = tuple(z + b * _bcast(d, z) for z, b, d in zip(zr, b1, dh))
            h2 = den(tuple(z.to(t.dtype) for z, t in zip(z1, zt)), code(*zip(*plus)), *args)
            b2 = tuple((h.float() - z) / _bcast(1 - t - d, z) for h, z, t, d in zip(h2, z1, tr, dh))
            target = tuple((a + b) / 2 for a, b in zip(b1, b2))
        vhat = tuple((sub(o).float() - z) / _bcast(1 - t, z) for o, z, t in zip(out, zr, tr))
        boot = per_frame([_bcast(wt * (1 - t) ** 2, z) * (v - g) ** 2 for v, g, z, t, wt in zip(vhat, target, zr, tr, wr)])
        loss = loss.index_put((r.nonzero()[:, 0],), boot)
    return loss


def shortcut_ladder(cfg):
    """The sampler's K = shortcut.sampler_steps evaluations (a power of two <= k_max, Dreamer 4: 4): (signal index, tau)
    from tau = 0, the step index log2 K, the step size 1 / K."""
    k, K = cfg["shortcut"]["k_max"], cfg["shortcut"]["sampler_steps"]
    assert K >= 1 and K & (K - 1) == 0 and K <= k, f"shortcut sampler steps {K} must be a power of two <= k_max {k}"
    return [(i * (k // K), i / K) for i in range(K)], K.bit_length() - 1, 1 / K


def sample(den: Denoiser, prev_action, memory, fix, cache, pos, cfg, gen=None, choose=None, place=None):
    """One frame per stream, Dreamer 4's sampler (nicklashansen sample_one_timestep_packed): from pure noise, K
    evaluations at the step size 1 / K, z <- z + (x1_hat - z) / (1 - tau) d (the last lands on x1_hat), x1_hat clipped
    to its data range. These evaluations never commit to the cache; the finished frame then enters the context once
    (context_pass). The cascade of decision 1: periphery and lighting first (the glimpse tokens, which they never read,
    held at a placeholder), then the glimpse given them, slightly corrupted to the context signal level and labelled at
    the finest step; `choose(p, v) -> fix` may set the fixation between the two stages, and is then returned beside the
    frame. pos [B, 1, 2]: the frame's position (spatial RoPE): awake the sensed one, in a dream the sampled one. place:
    the frame's place memory (PlaceStream, after its read())."""
    ladder, e, d = shortcut_ladder(cfg)
    k, dev, B = den.k_max, prev_action.device, len(prev_action)
    clamp = cfg["perception"]["tanh_clamp"]
    randn = lambda shp: torch.randn(shp, device=dev, generator=gen)
    code = lambda s_, e_: torch.full((B, 1), shortcut_code(s_, e_, k), device=dev)
    move = lambda z, x, tau: z + (x.float().clamp(-clamp, clamp) - z) / (1 - tau) * d
    dp, dg, dv = (m.in_features for m in den.inp)
    p, v = randn((B, 1, N, dp)), randn((B, 1, dv))
    g0 = torch.zeros((B, 1, G, dg), device=dev)                        # never read by the physical tokens
    for s_, tau in ladder:
        out, _ = den.step((p, g0, v), code(s_, e), prev_action, memory, fix, cache, pos, place=place)
        p, v = move(p, out[0], tau), move(v, out[2], tau)
    chosen = choose(p, v) if choose is not None else None
    fix = fix if chosen is None else chosen
    tc = cfg["shortcut"]["context_signal"]
    pc, vc = ((1 - tc / k) * randn(t.shape) + tc / k * t for t in (p, v))
    g, kept = randn((B, 1, G, dg)), []
    for i, (s_, tau) in enumerate(ladder):
        if i == 0:                                                       # one full pass keeps the physical keys / values
            xg = den.step((pc, g, vc), (code(tc, k.bit_length() - 1), code(s_, e)), prev_action, memory, fix, cache, pos, kept,
                          place)[0][1]
        else:                                                            # then the 9 glimpse tokens alone
            xg = den.glimpse_step(g, code(s_, e), prev_action, fix, cache, kept, pos)
        g = move(g, xg, tau)
    return (p, g, v) if chosen is None else ((p, g, v), fix)


def context_noise(parts, tau, gen=None):
    """Dreamer 4's slightly corrupted past input: one fresh draw at signal level tau per part."""
    return tuple((1 - tau) * torch.randn(x.shape, device=x.device, generator=gen) + tau * x for x in parts)


def context_pass(den: Denoiser, x, prev_action, memory, fix, cache, pos, cfg, gen=None, place=None, belief=None, heard=None):
    """Enter a finished frame into the context once: Dreamer 4's past inputs "slightly corrupted", one fresh draw to the
    context signal level, labelled at the finest step; one pass in its context role writes its keys / values. Returns the
    new cache. pos: the frame's position (spatial RoPE). place (PlaceStream): the pass also files the frame's row, with
    Mamba's state once it has taken the frame in, belief [B, 1, W]. heard: as in Denoiser.forward."""
    k, tc = den.k_max, cfg["shortcut"]["context_signal"]
    code = torch.full((len(prev_action), 1), shortcut_code(tc, k.bit_length() - 1, k), device=prev_action.device)
    if place is not None:
        place.capture = []
    _, new = den.step(context_noise(x, tc / k, gen), code, prev_action, memory, fix, cache, pos, place=place, heard=heard)
    if place is not None:
        place.commit(Percept(*x, fix), prev_action, belief)
    return den.commit(cache, new)


# ---- heads ----

def log_bin_prob(lo: Tensor, hi: Tensor, mu: Tensor, log_s: Tensor) -> Tensor:
    """log P(lo < X <= hi) for a logistic(mu, s); lo = -inf / hi = +inf give the absorbing edge bins (PixelCNN++)."""
    inv = torch.exp(-log_s)
    lo_inf, hi_inf = torch.isinf(lo), torch.isinf(hi)
    a = (torch.where(hi_inf, mu + 1, hi) - mu) * inv
    b = (torch.where(lo_inf, mu - 1, lo) - mu) * inv
    mid = a + torch.log(-torch.expm1(torch.minimum(b - a, torch.full_like(a, -1e-12)))) - F.softplus(a) - F.softplus(b)
    return torch.where(lo_inf & hi_inf, torch.zeros_like(a),
                       torch.where(lo_inf, -F.softplus(-a), torch.where(hi_inf, -F.softplus(b), mid)))


def pixel_nll(mean: Tensor, log_s: Tensor, pixels: Tensor) -> Tensor:
    """Discretised logistic NLL (PixelCNN++, one component) of uint8 pixels, nats per pixel."""
    y = pixels.float() / 127.5 - 1
    lo = torch.where(pixels == 0, torch.full_like(y, -math.inf), y - 1 / 255)
    hi = torch.where(pixels == 255, torch.full_like(y, math.inf), y + 1 / 255)
    return -log_bin_prob(lo, hi, mean.float(), log_s.float())


class PixelDecoder(nn.Module):
    """Per-cell pixel likelihood shared by TSP and the fovea reconstruction: mean from a per-cell feature, log scale
    (floored, PixelCNN++) from the lighting latent and the cell's screen position only."""

    def __init__(self, cfg):
        super().__init__()
        h, dv = cfg["heads"]["pixel_decoder"], cfg["perception"]["lighting"]["dim"]
        self.cell, self.floor = nn.Embedding(N, h["position_dim"]), h["log_scale_floor"]
        self.mean = mlp([h["hidden"], h["hidden"], CELL * CELL * 3])
        self.scale = mlp([dv + h["position_dim"], h["hidden"], CELL * CELL * 3])

    def forward(self, feat: Tensor, v: Tensor, cells: Tensor):
        vv = v.unsqueeze(-2).expand(*cells.shape, v.shape[-1])
        return self.mean(feat), self.scale(torch.cat([vv, self.cell(cells)], -1)).clamp(min=self.floor)


class TSP(nn.Module):
    """Trans-saccadic prediction: the glimpse cells' pixels from (predicted belief, periphery tokens of the window, v)
    before the glimpse is read. Also the fovea reconstruction adapter (glimpse tokens, v)."""

    def __init__(self, cfg):
        super().__init__()
        h, pc = cfg["heads"]["pixel_decoder"], cfg["perception"]
        dp, dg, dv = pc["periphery"]["token_dim"], pc["fovea"]["token_dim"], pc["lighting"]["dim"]
        self.cell = nn.Embedding(N, h["position_dim"])
        self.belief = nn.Linear(cfg["belief"]["width"], h["belief_dim"])
        self.tsp = nn.Sequential(mlp([dp + dv + h["position_dim"] + h["belief_dim"], h["hidden"], h["hidden"]]), nn.GELU())
        self.rec = nn.Sequential(mlp([dg + dv + h["position_dim"], h["hidden"], h["hidden"]]), nn.GELU())

    def predict(self, belief, p, v, cells):
        pw = torch.gather(p, -2, cells[..., None].expand(*cells.shape, p.shape[-1]))
        ctx = torch.cat([v, self.belief(belief)], -1).unsqueeze(-2).expand(*cells.shape, -1)
        return self.tsp(torch.cat([pw, self.cell(cells), ctx], -1))

    def reconstruct(self, g, v, cells):
        return self.rec(torch.cat([g, self.cell(cells), v.unsqueeze(-2).expand(*cells.shape, v.shape[-1])], -1))


class Outcome(nn.Module):
    """Reward: a categorical over uniform bins of symlog(r); a sampled bin decodes to the train-split mean of
    its rewards (buffer bin_value). Continuation: Bernoulli given (belief, percept, reward). The forecasts read the same
    trunk and layers with a learned mask in the percept's place, and one further reward layer per distance ahead
    (Dreamer 4's multi-token prediction, Eq. 9)."""

    def __init__(self, cfg):
        super().__init__()
        h, r = cfg["heads"]["outcome"], cfg["heads"]["reward"]
        W = cfg["belief"]["width"]
        self.bins = r["bins"]
        self.trunk = mlp([2 * W, h["hidden"], h["hidden"]])
        self.trunk.append(nn.GELU())
        self.reward = nn.Linear(h["hidden"], self.bins)
        self.cont = mlp([h["hidden"] + 1, h["hidden"], 1])
        lo, hi = (math.copysign(math.log1p(abs(x)), x) for x in r["support"])
        self.register_buffer("edges", torch.linspace(lo, hi, self.bins + 1))
        self.register_buffer("bin_value", torch.sign((self.edges[:-1] + self.edges[1:]) / 2)
                             * torch.expm1(((self.edges[:-1] + self.edges[1:]) / 2).abs()))
        self.mask = nn.Parameter(torch.zeros(W))                         # the forecast's percept stand-in
        self.ahead = nn.ModuleList(nn.Linear(h["hidden"], self.bins) for _ in range(cfg["heads"]["forecast"]["reward_distances"] - 1))

    def ahead_logp(self, h: Tensor, r: Tensor, d: int) -> Tensor:
        """The forecast at distance d >= 2: log P(bin of r) from that distance's output layer (distance 1 has the
        reactive head's)."""
        return self.ahead[d - 2](h).float().log_softmax(-1).gather(-1, self.bin_of(r)[..., None])[..., 0]

    def features(self, belief, embed):
        """embed = None: the forecast, the outcome from the belief predicted before the percept."""
        embed = self.mask.to(belief.dtype).expand_as(belief) if embed is None else embed
        return self.trunk(torch.cat([belief, embed], -1))

    def bin_of(self, r: Tensor) -> Tensor:
        """The bin of a raw reward (as saccade.eval.calib.reward_bin)."""
        lo, hi = self.edges[0], self.edges[-1]
        return ((SYMLOG(r.float()) - lo) / (hi - lo) * self.bins).floor().long().clamp(0, self.bins - 1)

    def bin_logp(self, h: Tensor) -> Tensor:
        """log P(bin) for every bin [..., bins]."""
        return self.reward(h).float().log_softmax(-1)

    @torch.no_grad()
    def surprise(self, belief, r, ended):
        """What came with a frame, its reward r and whether it ended the life, less what the belief predicted before it expected [.., bins + 1]: bin by bin, then the ending's
        chance given that reward. Signed, in the forecast's own units (Codex, 20261223_context_review: heads_belief.json, resR)."""
        h = self.features(belief, None)
        came = torch.cat([F.one_hot(self.bin_of(r), self.bins).float(), ended.float()[..., None]], -1)
        return came - torch.cat([self.bin_logp(h).exp(), torch.sigmoid(-self.cont_logit(h, r).float())[..., None]], -1)

    def reward_logp(self, h: Tensor, r: Tensor) -> Tensor:
        return self.bin_logp(h).gather(-1, self.bin_of(r)[..., None])[..., 0]

    def sample_reward(self, h: Tensor, gen=None) -> Tensor:
        k = torch.multinomial(self.bin_logp(h).exp().reshape(-1, self.bins), 1, generator=gen).reshape(h.shape[:-1])
        return self.bin_value[k]

    def cont_logit(self, h: Tensor, r: Tensor) -> Tensor:
        return self.cont(torch.cat([h, SYMLOG(r.float())[..., None].to(h.dtype)], -1))[..., 0]


class Harmoniser(nn.Module):
    """HarmonyDream: sum over groups of L_g / sigma_g + log(1 + sigma_g). sigma_g is set, at every
    training call, to the objective's stationary point for the group's running mean loss mu_g, sigma^2 = mu (1 + sigma)
    (HarmonyDream App. B), mu_g an exponential running mean at `rate` (DreamerV3's normalisers: 0.01, danijar/dreamerv3
    configs.yaml), started at the first loss; no gradient reaches sigma."""

    def __init__(self, groups, rate):
        super().__init__()
        self.groups, self.rate = list(groups), rate
        self.register_buffer("log_sigma", torch.zeros(len(self.groups)))
        self.register_buffer("mu", torch.full((len(self.groups),), float("nan")))

    def forward(self, losses: dict) -> Tensor:
        if self.training:
            with torch.no_grad():
                loss = torch.stack([losses[g].detach().float() for g in self.groups])
                mu = torch.where(torch.isnan(self.mu), loss, (1 - self.rate) * self.mu + self.rate * loss)
                self.mu.copy_(mu)
                self.log_sigma.copy_(((mu + (mu * mu + 4 * mu).sqrt()) / 2).log())
        s = self.log_sigma.exp()
        return sum(losses[g] / s[i] + torch.log1p(s[i]) for i, g in enumerate(self.groups))


class Record(nn.Module):
    """The spatial history (20261116_temporal_memory, tests 2-3): per periphery cell, a fixed S4D-Lin record of every
    channel of its own coarse token (Gu et al. 2022, S4D: A_n = -1/2 + i pi n for n < modes, B = 1, the S4D listing's
    bilinear step at dt), reset at episode starts; features = real then imaginary parts (channel-major, then mode).
    Built from stop-gradient tokens: a denoiser input. No parameters."""

    def __init__(self, cfg):
        super().__init__()
        r = cfg["record"]
        n = torch.arange(r["modes"], dtype=torch.float64)
        A, dt = torch.complex(torch.full_like(n, -0.5), math.pi * n), r["dt"]
        self.register_buffer("a", ((1 + dt * A / 2) / (1 - dt * A / 2)).to(torch.complex64), persistent=False)
        self.register_buffer("b", (dt / (1 - dt * A / 2)).to(torch.complex64), persistent=False)
        self.dim = self.size(cfg)

    @staticmethod
    def size(cfg) -> int:
        """Features per cell."""
        return 2 * cfg["perception"]["periphery"]["token_dim"] * cfg["record"]["modes"]

    def zero(self, batch: int, device=None) -> Tensor:
        return torch.zeros(batch, N, self.dim, device=device or self.a.device)

    @torch.no_grad()
    def scan(self, p: Tensor, first: Tensor, state: Tensor):
        """p [B, L, 81, C] the periphery tokens, first [B, L] episode starts, state [B, 81, dim] after the frame before
        frame 0 -> (the record through the previous frame, for every frame: the denoiser's input; the state after every
        frame: Mamba's input, the last one carried), both [B, L, 81, dim] fp32."""
        if FU.ENABLED and p.is_cuda:
            return FU.record(p, first, state, self.a, self.b)
        half = self.dim // 2
        s = torch.complex(state[..., :half], state[..., half:]).unflatten(-1, (p.shape[-1], -1))
        feat = lambda z: torch.cat([z.real.flatten(-2), z.imag.flatten(-2)], -1)
        inp, st = [], []
        for i in range(p.shape[1]):
            s = torch.where(first[:, i, None, None, None], torch.zeros_like(s), s)
            inp.append(feat(s))
            s = self.a * s + self.b * p[:, i].float()[..., None]
            st.append(feat(s))
        return torch.stack(inp, 1), torch.stack(st, 1)


class Movement(nn.Module):
    """The movement head (AGENT.md decision 6 item 8; Codex's form, 20261216_aw1_readouts models.py, Readout "world"):
    the command's query attends over a frame's last-block tokens (physical, glimpse, lighting, memory) and gives a
    categorical over the sensed displacements. Its caller detaches the tokens: no gradient into the world."""

    def __init__(self, cfg, n):
        super().__init__()
        h, W = cfg["heads"]["movement"], cfg["denoiser"]["width"]
        self.register_buffer("codes", torch.tensor(h["displacements"], dtype=torch.long))
        self.command = nn.Embedding(cfg["data"]["actions"], h["command_dim"])
        self.key = nn.Sequential(nn.Linear(h["command_dim"], h["query_dim"]), nn.GELU())
        self.query, self.position = nn.Linear(h["query_dim"], h["heads"] * W), nn.Linear(h["query_dim"], h["heads"] * n)
        self.read = nn.Sequential(nn.Linear(h["heads"] * W, h["query_dim"]), nn.LayerNorm(h["query_dim"]), nn.GELU())
        self.out = mlp([h["query_dim"], *h["hidden"], len(h["displacements"])])
        self.H, self.W = h["heads"], W

    def forward(self, tok: Tensor, action: Tensor) -> Tensor:
        """tok [..., n, W], action [...] -> logits over the displacements [..., len(codes)]."""
        k = F.layer_norm(tok.reshape(-1, *tok.shape[-2:]).float(), (self.W,))
        q = self.key(self.command(action.reshape(-1)))
        att = (torch.einsum("bhw,bnw->bhn", self.query(q).view(-1, self.H, self.W), k) * self.W ** -0.5
               + self.position(q).view(-1, self.H, k.shape[1])).softmax(-1)
        return self.out(self.read(torch.einsum("bhn,bnw->bhw", att, k).flatten(1))).view(*action.shape, -1)


class M0(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.perception, self.denoiser = Perception(cfg), Denoiser(cfg)
        self.belief = Belief(cfg, self.denoiser.place.fields)            # (it asks through the memory's key)
        self.pixels, self.tsp, self.outcome = PixelDecoder(cfg), TSP(cfg), Outcome(cfg)
        self.harmoniser = Harmoniser(cfg["losses"]["groups"], cfg["losses"]["harmoniser_rate"])
        self.record = Record(cfg)                                        # the spatial history (no parameters)
        self.movement = Movement(cfg, NT + self.denoiser.K)

    def recall(self, belief, record):
        """What the denoiser is told of the past: the predicted belief [.., W] as memory tokens, and each cell's read of its spatial record [.., 81, dim] through the frame before."""
        return self.belief.memory(belief), self.denoiser.record_read(record)

    def param_groups(self):
        """AdamW groups: encoder (perception) at encoder_lr_scale; weight decay only on Linear / Conv weights, as
        DIAMOND's configure_opt (biases, norms, embeddings, raw tables, Mamba's A / D / dt and the harmoniser excluded)."""
        o = self.cfg["optimizer"]
        decayed = {id(m.weight) for m in self.modules() if isinstance(m, (nn.Linear, nn.Conv1d, nn.Conv2d))}
        groups = {}
        for name, prm in self.named_parameters():
            enc = name.startswith("perception.")
            groups.setdefault((enc, id(prm) in decayed), []).append(prm)
        return [{"params": v, "lr_scale": o["encoder_lr_scale"] if enc else 1.0,
                 "weight_decay": o["weight_decay"] if decay else 0.0} for (enc, decay), v in groups.items()]
