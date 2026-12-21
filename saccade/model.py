"""M0 networks (saccade/design/M0_CODE.md; STEP_SPEC §7): perception, the Mamba belief, the space-time denoiser with
shortcut forcing (canonical since P1-F4, 11-07), and the grounding and outcome heads. Every number comes from saccade/m0.yaml (cfg); reasons live in the specs.
Shapes: N = 81 periphery cells (9 x 9, rows 7-8 the HUD), G = 9 glimpse cells (a 3 x 3 window), K memory tokens.
"""
import copy, math
from dataclasses import dataclass, fields

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from saccade import fused as FU

GRID, CELL, N, G = 9, 7, 81, 9
SYMLOG = lambda x: torch.sign(x) * torch.log1p(x.abs())


def mlp(sizes, act=nn.GELU):
    layers = []
    for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
        layers += [nn.Linear(a, b)] + ([act()] if i < len(sizes) - 2 else [])
    return nn.Sequential(*layers)


def out_map(x: Tensor, s: float) -> Tensor:
    """Token scale (LOSSES principle 7): layer norm over the token's channels without affine, then C(z) = s tanh(z / s)."""
    return s * torch.tanh(F.layer_norm(x.float(), x.shape[-1:]) / s)


def widen(layer: nn.Linear, n: int) -> nn.Linear:
    """Input columns appended at zero up to n (P1.6, Codex's review 11-20): a widened read starts as the narrower one,
    whose own draws, bias and the module's later draws stay P1.5's; the new columns still receive gradients."""
    if n > layer.in_features:
        w = layer.weight.data
        layer.weight = nn.Parameter(torch.cat([w, w.new_zeros(layer.out_features, n - layer.in_features)], 1))
        layer.in_features = n
    return layer


def window(fix: Tensor) -> Tensor:
    """Fixation centres [..., 2] (row, col) -> the 9 cell indices of their 3 x 3 window, row-major [..., 9]."""
    d = torch.arange(-1, 2, device=fix.device)
    r, c = fix[..., 0, None, None] + d[:, None], fix[..., 1, None, None] + d[None, :]
    return (r * GRID + c).flatten(-2)


def crop(frames: Tensor, fix: Tensor) -> Tensor:
    """uint8 frames [..., S, S, 3] (S = 9 cells; 63 in Craftax) -> the full-resolution 3 x 3-cell crop at the fixation
    [..., 3 S / 9, 3 S / 9, 3]."""
    n = frames.shape[-2] // GRID
    lead, f, x = frames.shape[:-3], frames.reshape(-1, *frames.shape[-3:]), fix.reshape(-1, 2)
    a = torch.arange(3 * n, device=frames.device)
    r, c = (x[:, 0, None] - 1) * n + a, (x[:, 1, None] - 1) * n + a
    return f[torch.arange(len(f), device=f.device)[:, None, None], r[:, :, None], c[:, None, :]].reshape(*lead, 3 * n, 3 * n, 3)


def cell_pixels(crop_: Tensor) -> Tensor:
    """[..., 3 n, 3 n, 3] -> per cell of the window [..., 9, n n 3] (Craftax: 7 x 7 x 3 = 147; cells row-major)."""
    n = crop_.shape[-2] // 3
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
        self.acuity, self.s, self.cell = pp["acuity"], pp["tanh_clamp"], cfg["perception"].get("cell", CELL)
        self.piece = pf.get("checkpoint")                                # frames per recomputed fovea piece (None: stored)
        h = pp["hidden"]
        self.light = mlp([6, *pl["hidden"], pl["dim"]])
        self.p_layers = nn.ModuleList([nn.Linear(3 * self.acuity ** 2, h[0]), nn.Linear(h[0], h[1])])
        self.p_out = nn.Linear(h[1], pp["token_dim"])
        self.film = nn.ModuleList([nn.Linear(pl["dim"], 2 * w) for w in h])
        for f in self.film:
            nn.init.zeros_(f.weight), nn.init.zeros_(f.bias)
        ch = pf["channels"]
        self.fovea = nn.Sequential(nn.Conv2d(3, ch, 3, padding=1), nn.GELU(), nn.Conv2d(ch, ch, 3, padding=1), nn.GELU(),
                                   nn.Conv2d(ch, ch, self.cell, stride=self.cell), nn.GELU(),
                                   nn.Conv2d(ch, pf["token_dim"], 3, padding=1))

    def periphery(self, frames: Tensor):
        """The observation available before fixation."""
        lead = frames.shape[:-3]
        f, n = frames.reshape(-1, *frames.shape[-3:]), self.cell
        x = f.float() / 255
        v = out_map(self.light(torch.cat([x.mean((1, 2)), x.std((1, 2))], -1)), self.s)
        cells = f.reshape(-1, GRID, n, GRID, n, 3).permute(0, 1, 3, 5, 2, 4).reshape(-1, 3, n, n).float()
        cells = torch.round(F.adaptive_avg_pool2d(cells, self.acuity)) if self.acuity < n else cells
        h = cells.reshape(len(f), N, -1) / 127.5 - 1
        for layer, film in zip(self.p_layers, self.film):
            gain, shift = film(v).unsqueeze(1).chunk(2, -1)
            h = F.gelu(layer(h)) * (1 + gain) + shift
        p = out_map(self.p_out(h), self.s)
        return p.reshape(*lead, N, -1), v.reshape(*lead, -1)

    def sharp(self, crops: Tensor) -> Tensor:
        """Encode real pixels at the selected fixation."""
        c = crops.permute(0, 3, 1, 2).float() / 127.5 - 1
        if self.piece:                                                   # in pieces of frames, recomputed in backward:
            grad = torch.is_grad_enabled()                               # 32 px cells (Pac-Man) hold ~4.7 MB per frame
            g = torch.cat([checkpoint(self.fovea, x, use_reentrant=False) if grad else self.fovea(x) for x in c.split(self.piece)])
        else:
            g = self.fovea(c)
        return out_map(g.flatten(2).transpose(1, 2), self.s)

    def forward(self, frames: Tensor, fix: Tensor) -> Percept:
        p, v = self.periphery(frames)
        flat = frames.reshape(-1, *frames.shape[-3:])
        g = self.sharp(crop(flat, fix.reshape(-1, 2)))
        return Percept(p, g.reshape(*frames.shape[:-3], G, -1), v, fix)


# ---- belief: Mamba-2 (ported from d4mj/mamba_recurrence.py) ----

@dataclass(frozen=True)
class MambaCarry:
    conv: Tensor                                                         # B, inner + 2 d_state, d_conv (newest right)
    ssm: Tensor                                                          # B, heads, headdim, d_state; FP32


class FunctionalMamba2(nn.Module):
    """d4mj's functional carry around upstream Mamba2 (state-spaces/mamba; Tri Dao, Albert Gu; Apache-2.0), extended
    with episode starts inside a chunk (CURRICULUM §1): seq_idx is LOCAL, 0 for the segment continuing the carried
    state and incremented at each episode start (the installed kernel drops the carried state when the first index
    differs from 0); the short convolution is reset at the same starts (the kernel's seq_idx does not reach it)."""

    def __init__(self, b):
        super().__init__()
        from mamba_ssm.modules.mamba2 import Mamba2

        self.backend = b["backend"]
        self.core = Mamba2(
            d_model=b["width"], d_state=b["d_state"], d_conv=b["d_conv"], conv_init=None, expand=b["expand"],
            headdim=b["headdim"], d_ssm=None, ngroups=b["ngroups"], A_init_range=tuple(b["A_init_range"]),
            D_has_hdim=False, rmsnorm=True, norm_before_gate=b["norm_before_gate"], dt_min=b["dt_range"][0],
            dt_max=b["dt_range"][1], dt_init_floor=b["dt_init_floor"], dt_limit=(0.0, float("inf")), bias=b["bias"],
            conv_bias=b["conv_bias"], chunk_size=b["chunk_size"], use_mem_eff_path=False, layer_idx=0,
            process_group=None, sequence_parallel=False)

    def initial(self, batch: int, device=None) -> MambaCarry:
        c, dev = self.core, device or self.core.in_proj.weight.device
        return MambaCarry(torch.zeros(batch, c.d_ssm + 2 * c.d_state, c.d_conv, device=dev),
                          torch.zeros(batch, c.nheads, c.headdim, c.d_state, device=dev))

    def forward(self, inputs: Tensor, carry: MambaCarry, seq_idx: Tensor | None = None, backend: str | None = None):
        c, K = self.core, self.core.d_conv
        z, xbc, dt = torch.split(c.in_proj(inputs), [c.d_ssm, c.d_ssm + 2 * c.d_state, c.nheads], dim=-1)
        raw = xbc.transpose(1, 2)
        full = torch.cat((carry.conv.to(raw.dtype), raw), dim=-1)                    # B, C, K + L
        win = full[:, :, 1:].unfold(-1, K, 1)                                         # B, C, L, K: inputs t-K+1..t
        final_conv = full[:, :, -K:]
        if seq_idx is not None:
            seg = F.pad(seq_idx, (K, 0))                                              # carried inputs: segment 0
            win = win * (seg[:, 1:].unfold(-1, K, 1) == seq_idx[..., None])[:, None].to(win.dtype)
            final_conv = final_conv * (seg[:, -K:] == seq_idx[:, -1:])[:, None].to(win.dtype)
        filtered = F.silu((win * c.conv1d.weight[:, 0, None, :]).sum(-1) + c.conv1d.bias[:, None]).transpose(1, 2)
        x, b, cc = torch.split(filtered, [c.d_ssm, c.d_state, c.d_state], dim=-1)
        x = x.reshape(*x.shape[:2], c.nheads, c.headdim)
        if (backend or self.backend) == "reference":
            y, final_ssm = self._reference_ssm(x, b, cc, dt, carry.ssm, seq_idx)
        else:
            from mamba_ssm.ops.triton.ssd_combined import mamba_chunk_scan_combined

            y, final_ssm = mamba_chunk_scan_combined(
                x, dt, -c.A_log.float().exp(), b.unsqueeze(2), cc.unsqueeze(2), chunk_size=c.chunk_size, D=c.D,
                dt_bias=c.dt_bias, initial_states=carry.ssm,
                seq_idx=None if seq_idx is None else seq_idx.to(torch.int32).contiguous(), dt_softplus=True,
                return_final_states=True, state_dtype=torch.float32)
        # Source RMSNormGated(norm_before_gate=False): norm(y * silu(z)).
        gated = y.flatten(2).float() * F.silu(z.float())
        normalized = gated * torch.rsqrt(gated.square().mean(-1, keepdim=True) + c.norm.eps) * c.norm.weight.float()
        return c.out_proj(normalized.to(z.dtype)), MambaCarry(final_conv.clone(), final_ssm.float())

    def _reference_ssm(self, x, b, c, dt, initial, seq_idx):
        core = self.core
        with torch.autocast(device_type=x.device.type, enabled=False):
            x, b, c = x.float(), b.float(), c.float()
            delta = F.softplus(dt.float() + core.dt_bias.float())
            a = -core.A_log.float().exp()
            state, outputs = initial.float(), []
            for t in range(x.shape[1]):
                if seq_idx is not None:
                    prev = seq_idx[:, t - 1] if t else torch.zeros_like(seq_idx[:, 0])
                    state = state * (seq_idx[:, t] == prev).float()[:, None, None, None]
                decay = (delta[:, t] * a).exp()[:, :, None, None]
                state = decay * state + delta[:, t, :, None, None] * x[:, t, :, :, None] * b[:, t, None, None, :]
                outputs.append((state * c[:, t, None, None, :]).sum(-1) + core.D[None, :, None].float() * x[:, t])
            return torch.stack(outputs, 1), state


@dataclass(frozen=True)
class Mamba3Carry:
    angle: Tensor                                                        # B, heads, rope angles (cumulative)
    ssm: Tensor                                                          # B, heads, headdim, d_state; FP32
    k: Tensor                                                            # B, heads, d_state: the last input's key and value
    v: Tensor                                                            # B, heads, headdim   (trapezoidal step)


class FunctionalMamba3(nn.Module):
    """Official Mamba-3 (Lahoti et al., ICLR 2026; installed mamba_ssm 2.3.2 modules/mamba3.py, SISO) with
    FunctionalMamba2's carry (P1.5, user 11-16). The module's forward exposes no initial state; its kernel does
    (mamba3_siso_combined: Input_States, return_final_states, cu_seqlens), so this is the module's own forward, line for
    line, with state passing. seq_idx is LOCAL as FunctionalMamba2's: each stream's chunk is split at its episode starts
    into variable-length segments; the segment with index 0 continues the carried state, every other starts at zero.
    Mamba-3 has no short convolution (its paper: BC bias + trapezoidal step make it redundant)."""

    def __init__(self, b):
        super().__init__()
        from mamba_ssm.modules.mamba3 import Mamba3

        self.core = Mamba3(d_model=b["width"], d_state=b["d_state"], expand=b["expand"], headdim=b["headdim"],
                           ngroups=b["ngroups"], is_mimo=False, chunk_size=b["mamba3"]["chunk_size"], layer_idx=0)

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
        y, angle, ssm, k, v = mamba3_siso_combined(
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
        return c.out_proj(y.to(x.dtype)), Mamba3Carry(angle[last], ssm[last].float(), k[last], v[last])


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
    """Mamba over the interleaved sequence [percept_t + reward + termination], [a_t] (STEP_SPEC 7). The output after
    the percept token is the corrected belief b_t (what the actor reads); after the action token, the predicted belief
    of t + 1, projected to K memory tokens for the denoiser. The percept enters flattened and linearly projected
    (DRAMA); glimpse tokens are placed on a 9 x 9 canvas at their fixation's cells, with a mask, so the projection
    has weights per screen position."""

    def __init__(self, cfg):
        super().__init__()
        b, pc = cfg["belief"], cfg["perception"]
        W, self.K, Wd = b["width"], cfg["denoiser"]["memory_tokens"], cfg["denoiser"]["width"]
        self.percept_in = nn.Linear(N * (pc["periphery"]["token_dim"] + pc["fovea"]["token_dim"] + 1)
                                    + pc["lighting"]["dim"], W)
        self.outcome_in = nn.Linear(2, W)
        self.action = nn.Embedding(cfg["data"]["actions"], W)
        self.norms = nn.ModuleList([nn.RMSNorm(W, eps=b["norm_eps"]) for _ in range(b["layers"])])
        mixer = FunctionalMamba3 if b.get("mixer") == "mamba3" else FunctionalMamba2   # P1.5: Mamba-3 (user 11-16)
        self.mixers = nn.ModuleList([mixer(b) for _ in range(b["layers"])])
        self.final_norm = nn.RMSNorm(W, eps=b["norm_eps"])
        self.memory_out = nn.Linear(W, self.K * Wd)
        fusion = b["spatial_fusion"]                                     # P1-F1.6, canonical since F2
        assert fusion["kind"] == "joint_fine", "unknown spatial fusion kind"
        with torch.random.fork_rng(devices=[]):                          # its own draws: every other parameter keeps the
            torch.random.default_generator.manual_seed(fusion["init_seed"])   # earlier initial draws
            self.spatial_fusion = SpatialFusion(pc["periphery"]["token_dim"], pc["fovea"]["token_dim"],
                                                pc["lighting"]["dim"], fusion["hidden"], pc["periphery"]["tanh_clamp"])
        self.record_in = None
        if r := cfg.get("record"):                                       # P1.5: Mamba reads the spatial history (the split,
            with torch.random.fork_rng(devices=[]):                      # user 11-16): per cell to a token's width, then
                torch.random.default_generator.manual_seed(r["init_seed"])   # beside the flattened percept
                c = pc["periphery"]["token_dim"]
                self.record_in = nn.Sequential(nn.Linear(Record.size(cfg, coarse=True), c), nn.Flatten(-2), nn.Linear(N * c, W))
            widen(self.record_in[0], Record.size(cfg))                   # P1.6: the fovea group's columns, at zero

    def initial(self, batch: int, device=None):
        return tuple(m.initial(batch, device) for m in self.mixers)

    def percept_embed(self, P: Percept, record: Tensor | None = None) -> Tensor:
        """With the spatial history (P1.5), `record` [.., 81, dim] is its state after this percept's frame."""
        cells = window(P.fix)
        fine = self.spatial_fusion(P, cells)
        canvas = fine.new_zeros(*fine.shape[:-2], N, fine.shape[-1]).scatter(-2, cells[..., None].expand_as(fine), fine)
        mask = P.g.new_zeros(*P.g.shape[:-2], N).scatter(-1, cells, 1.0)
        emb = self.percept_in(torch.cat([P.p.flatten(-2), canvas.flatten(-2), mask, P.v], -1))
        return emb if self.record_in is None else emb + self.record_in(record)

    def tokens(self, embed: Tensor, reward: Tensor, terminated: Tensor, action: Tensor) -> Tensor:
        """[B, T, W] percept embeddings + outcomes, actions [B, T] -> interleaved [B, 2T, W]."""
        pt = embed + self.outcome_in(torch.stack([SYMLOG(reward), terminated.float()], -1).to(embed.dtype))
        return torch.stack([pt, self.action(action).to(pt.dtype)], 2).flatten(1, 2)

    def forward(self, x: Tensor, carry, seq_idx: Tensor | None = None, backend: str | None = None):
        out = []
        for norm, mixer, c in zip(self.norms, self.mixers, carry):
            y, c = mixer(norm(x), c, seq_idx, backend)
            x = x + y
            out.append(c)
        return self.final_norm(x), tuple(out)

    def memory(self, b: Tensor) -> Tensor:
        return self.memory_out(b).unflatten(-1, (self.K, -1))


def carry_rows(carry, rows):
    return tuple(type(c)(*(getattr(c, f.name)[rows] for f in fields(c))) for c in carry)


def carry_put(carry, rows, part):
    for c, p in zip(carry, part):                                        # MambaCarry or Mamba3Carry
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
        self.temporal, self.past = temporal, False                    # past: earlier frames' glimpse keys (Denoiser)
        self.n1, self.n2 = nn.RMSNorm(W, elementwise_affine=False), nn.RMSNorm(W, elementwise_affine=False)
        self.attn = Attention(W, H)
        self.gate_up, self.down = nn.Linear(W, 2 * hidden, bias=False), nn.Linear(hidden, W, bias=False)
        self.mod = nn.Linear(W, 6 * W)
        nn.init.zeros_(self.mod.weight), nn.init.zeros_(self.mod.bias)

    def mlp(self, h):
        a, b = self.gate_up(h).chunk(2, -1)
        return self.down(F.silu(a) * b)

    def forward(self, x, c, ang, mask=None, cache=None, phys=None, pkv=None, ctx=None, place=None):
        """x [B, T, n, W]. c = the (physical, glimpse) conditionings [B, T, W], applied to their token groups (glimpse
        tokens N:N+G, the rest physical; TEACHING 10 / 10a), or one conditioning in a glimpse-only pass (x = the 9
        glimpse tokens). Spatial: ang [B, T, n, hd/2]; with phys (the physical token indices) the physical queries attend
        only to physical keys, whose keys / values are returned; pkv (glimpse-only pass): those keys / values, around
        which the glimpse's own are placed in the full frame's order. Temporal: dense_time (mask = its window, cache =
        streaming, pkv = this frame's full keys / values in a glimpse-only pass, ctx = another stream's keys / values
        for the earlier frames: Denoiser.estimate). place: the place memory's read at this layer, x -> x, after the
        attention (World-T3 Eq. 6; PlaceMemory).
        The chunked factorised training pass on CUDA under bf16 autocast runs fused kernels (fused.py), the same
        computation with the same rounding sites."""
        if (isinstance(c, tuple) and phys is not None and pkv is None and x.shape[1] > 1 and x.shape[2] <= 128
                and x.shape[-1] % 32 == 0 and x.is_contiguous() and FU.bf16_autocast(x)):
            p, g = (self.mod(F.silu(z)) for z in c)                       # [B, T, 6W]: shift, scale, gate; shift, scale, gate
            W = x.shape[-1]
            mix = lambda t, i, add=None: FU.Modulate.apply(t, p[..., i * W:(i + 2 - (add is not None)) * W],
                                                           g[..., i * W:(i + 2 - (add is not None)) * W], add, N, G)
            h = mix(self.n1(x), 0)
            if self.temporal:
                a, new = self.dense_time(h, ang, mask, cache, phys, None, ctx)
            else:                                                        # physical rows = phys (Denoiser.phys)
                q, k, v = self.attn.project(h, ang)
                sel = lambda t: torch.cat((t[..., :N, :], t[..., N + G:, :]), -2)
                new = sel(k), sel(v)
                sdpa = lambda qq, kk, vv: self.attn.out(F.scaled_dot_product_attention(
                    qq.flatten(0, 1), kk.flatten(0, 1), vv.flatten(0, 1)).unflatten(0, qq.shape[:2]).transpose(-2, -3).flatten(-2))
                ap, ag = sdpa(sel(q), *new), sdpa(q[..., N:N + G, :], k, v)
                a = torch.cat((ap[:, :, :N], ag, ap[:, :, N:]), 2)
            x = mix(a, 2, x)
            x = x if place is None else place(x)
            return mix(self.down(FU.SwiGLU.apply(self.gate_up(mix(self.n2(x), 3)))), 5, x), new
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
            if phys is None:                                                 # glimpse-only pass: every key
                a = self.attn.attend(q, k, v)
            else:
                sel = lambda t: t.index_select(-2, phys)
                new = sel(k), sel(v)
                ap, ag = self.attn.attend(sel(q), *new), self.attn.attend(q[..., N:N + G, :], k, v)
                a = torch.cat([ap[:, :, :N], ag, ap[:, :, N:]], 2)
        else:
            a, new = self.dense_time(h, ang, mask, cache, phys, pkv, ctx)
        if isinstance(c, tuple):
            x = x + grp(a, lambda t, j: t * pick(2, j))
            x = x if place is None else place(x)
            return x + grp(self.mlp(grp(self.n2(x), lambda t, j: t * (1 + pick(4, j)) + pick(3, j))), lambda t, j: t * pick(5, j)), new
        x = x + g1 * a
        x = x if place is None else place(x)
        return x + g2 * self.mlp(self.n2(x) * (1 + sc2) + sh2), new

    def dense_time(self, h, ang, win=None, cache=None, phys=None, cur=None, ctx=None):
        """Dense temporal attention (P1-F4): Dreamer 4's long-context layers before its "time factorized long context"
        step (2509.24527 Table 2, FVD 71 -> 91 when factorised): every token of a frame attends every token of its own
        frame and of the window's earlier frames, with 1D RoPE over frame positions; physical queries read physical keys
        only (decision 1, as in the spatial layers), or with self.past every key of the earlier frames and the physical
        keys of their own frame (TEACHING 10a's strictly-past route; AGENT.md decision 1, 12-03). h [B, T, n, W], ang [B, T, n, hd/2] per token (Denoiser.time_angles). Chunked: win = (frame index
        [T, w + 1] oldest first, allowed [B, T, w + 1]). Streaming (T = 1): cache = this layer's (k, v) of the committed
        frames [B, F, H, n, hd] (or None); this frame's (k, v) is returned to commit. Glimpse-only pass (h = the 9
        glimpse tokens): cur = this frame's full (k, v) from the full step, its glimpse rows replaced. Chunked with ctx
        (Denoiser.estimate): the window's earlier slots read ctx's (k, v) [B, T, H, n, hd], the frame's own slot its own.
        Chunked on CUDA under bf16 autocast (the training pass): the windows are views of the padded keys / values."""
        q, k, v = self.attn.project(h, ang)                              # [B, T, H, n, hd]
        if win is not None and ctx is None and cur is None and phys is not None and FU.bf16_autocast(h):
            (idx, ok), n = win, h.shape[2]
            w, (B, _, H) = idx.shape[1] - 1, q.shape[:3]
            pack = lambda t: F.pad(t.transpose(1, 2), (0, 0, 0, 0, w, 0)).unfold(2, w + 1, 1).movedim(-1, 3).flatten(3, 4)
            kw, vw = pack(k).flatten(0, 1), pack(v).flatten(0, 1)        # [B H, T, (w + 1) n, hd], slot w the frame itself
            allowed = ok[:, None, :, None].repeat_interleave(n, -1)
            token = torch.arange((w + 1) * n, device=h.device)
            physical = (token % n < N) | (token % n >= N + G) | ((token < w * n) if self.past else False)

            def attend(qq, mask):
                o = F.scaled_dot_product_attention(qq.flatten(0, 1), kw, vw, attn_mask=mask.expand(-1, H, -1, -1, -1).flatten(0, 1))
                return self.attn.out(o.unflatten(0, (B, H)).permute(0, 2, 3, 1, 4).flatten(-2))
            qh = q.transpose(1, 2)
            ap = attend(torch.cat((qh[..., :N, :], qh[..., N + G:, :]), -2), allowed & physical)
            ag = attend(qh[..., N:N + G, :], allowed)
            return torch.cat([ap[:, :, :N], ag, ap[:, :, N:]], 2), (k, v)
        if cur is not None:
            k, v = (torch.cat([c[..., :N, :], t, c[..., N + G:, :]], -2) for c, t in zip(cur, (k, v)))
        new, n = (k, v), k.shape[-2]
        if win is not None:                                              # [B, H, T, (w + 1) n, hd] from shifted slices of
            idx, ok = win                                                # the front-padded frames (slot j = frame t - (w - j)):
            w, T = idx.shape[1] - 1, idx.shape[0]                        # an index gather's backward would accumulate the
            pad = lambda t: F.pad(t.transpose(1, 2), (0, 0, 0, 0, w, 0))  # repeated frames with atomics (not bitwise)
            if ctx is None:
                kw, vw = (torch.stack([p[:, :, j:j + T] for j in range(w + 1)], 3).flatten(3, 4) for p in (pad(k), pad(v)))
            else:                                                        # Denoiser.estimate: slot w the frame itself,
                kw, vw = (torch.stack([(po if j == w else ps)[:, :, j:j + T] for j in range(w + 1)], 3).flatten(3, 4)
                          for po, ps in ((pad(k), pad(ctx[0])), (pad(v), pad(ctx[1]))))   # earlier slots ctx's frames
            allowed = ok[:, None, :, None].repeat_interleave(n, -1)         # [B, 1, T, 1, (w + 1) n]: broadcast, never expanded
        else:
            if cache is not None and cache[0] is not None:
                k, v = torch.cat([cache[0], k], 1), torch.cat([cache[1], v], 1)         # [B, F + 1, H, n, hd]
            kw, vw = (t.permute(0, 2, 1, 3, 4).flatten(2, 3)[:, :, None] for t in (k, v))   # [B, H, 1, (F + 1) n, hd]
            allowed = None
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
        if self.past:                                                    # the frame's own slot is the last n keys
            physical[:-n] = True
        ap = attend(qh.index_select(-2, phys), physical if allowed is None else allowed & physical)
        ag = attend(qh[..., N:N + G, :], allowed)
        return torch.cat([ap[:, :, :N], ag, ap[:, :, N:]], 2), new


class Denoiser(nn.Module):
    """Tokens per frame: 81 periphery (at their cells), 9 glimpse (at their fixation's cells), 1 lighting, K memory
    (the predicted belief). Positions: learned absolute 2D + axial 2D RoPE for cell tokens (Heo et al.), none for
    lighting and memory; 1D RoPE over frames in the dense temporal layers. Factorised (decision 1, TEACHING 10 / 10a):
    physical tokens never attend to their frame's glimpse tokens (with denoiser.past_glimpses they read the earlier
    frames' in the temporal layers; without it none), and the two groups have their own noise levels and adaLN
    conditioning (UniDiffuser). Conditioning per frame and group: discrete embeddings of the shortcut signal level and
    step size (Dreamer 4) plus the previous action's embedding (zero at an episode's first frame), projected, by
    adaLN-Zero."""

    def __init__(self, cfg):
        super().__init__()
        d, pc, e = cfg["denoiser"], cfg["perception"], cfg["edm"]
        assert d["factorised"] and d["temporal_attention"] == "dense" and e["objective"] == "shortcut_forcing", \
            "the canonical denoiser (P1-F4, 11-07); earlier recipes run from commit fa6edd1a"
        W, H = d["width"], d["heads"]
        self.W, self.hd, self.K, self.window = W, W // H, d["memory_tokens"], d["temporal_window"]
        dims = (pc["periphery"]["token_dim"], pc["fovea"]["token_dim"], pc["lighting"]["dim"])
        self.inp = nn.ModuleList([nn.Linear(k, W) for k in dims])
        self.pos = nn.Parameter(torch.randn(N, W) * 0.02)
        self.kind = nn.Parameter(torch.randn(4, W) * 0.02)
        nf = d["cond_channels"]
        self.register_buffer("fourier", torch.randn(nf // 2))           # unused since P1-F4 (EDM's noise features); its
        self.action = nn.Embedding(cfg["data"]["actions"], nf)          # draw keeps every later initial draw, and F4's
        self.cond_proj = nn.Sequential(nn.Linear(nf, W), nn.SiLU(), nn.Linear(W, W))   # checkpoints load unchanged
        self.blocks = nn.ModuleList([Block(W, H, d["mlp_hidden"], (i + 1) % d["temporal_every"] == 0) for i in range(d["layers"])])
        for blk in self.blocks:
            blk.past = blk.temporal and d.get("past_glimpses", False)
        self.final_norm = nn.RMSNorm(W, elementwise_affine=False)
        self.final_mod = nn.Linear(W, 2 * W)
        self.out = nn.ModuleList([nn.Linear(W, k) for k in dims])
        for m in (self.final_mod, *self.out):
            nn.init.zeros_(m.weight), nn.init.zeros_(m.bias)
        hd = self.hd
        self.register_buffer("f_space", 1.0 / d["rope_theta_space"] ** (torch.arange(0, hd, 4)[: hd // 4].float() / hd))
        self.register_buffer("f_time", 1.0 / d["rope_theta_time"] ** (torch.arange(0, hd, 2).float() / hd))
        self.checkpoint = False
        self.spatial = d.get("spatial_rope", 0)                          # AGENT.md decision 3 item 7: location bands
        assert not self.spatial or (cfg.get("memory") and self.spatial < self.hd // 2), "spatial RoPE: the place memory's code, beside time bands"
        self.register_buffer("phys", torch.cat([torch.arange(N), torch.arange(N + G, N + G + 1 + self.K)]), persistent=False)
        self.k_max = e["shortcut"]["k_max"]                              # Dreamer 4: discrete signal-level and step-size
        assert self.k_max >= 2 and self.k_max & (self.k_max - 1) == 0   # embeddings (nicklashansen/dreamer4 model.py:
        with torch.random.fork_rng(devices=[]):                          # signal_embed k_max + 1, step_embed log2 + 1),
            torch.random.default_generator.manual_seed(e["shortcut"]["init_seed"])   # their own draws
            self.signal_embed = nn.Embedding(self.k_max + 1, nf)
            self.step_embed = nn.Embedding(self.k_max.bit_length(), nf)
        self.record_read = None
        if r := cfg.get("record"):                                       # P1.5: the spatial history's read, test 3's per-cell
            assert r["read"] == "mlp", "the MLP read (test 3, 20261116_temporal_memory; the user's choice 11-16)"   # MLP:
            with torch.random.fork_rng(devices=[]):                      # its own draws; the last layer zero-initialised
                torch.random.default_generator.manual_seed(r["read_init_seed"])   # (inert at the start, as in test 3)
                self.record_read = nn.Sequential(nn.Linear(Record.size(cfg, coarse=True), W), nn.GELU(), nn.Linear(W, W))
            nn.init.zeros_(self.record_read[2].weight), nn.init.zeros_(self.record_read[2].bias)
            widen(self.record_read[0], Record.size(cfg))                 # P1.6: the fovea group's columns, at zero
        self.place = None
        if cfg.get("memory"):                                            # AGENT.md decision 6 (AP1): its own draws, the
            with torch.random.fork_rng(devices=[]):                      # gates at zero (the start is the world without it)
                torch.random.default_generator.manual_seed(cfg["memory"]["init_seed"])
                self.place = PlaceMemory(cfg)

    def conds(self, code, prev_action):
        """The (physical, glimpse) conditionings from a pair of codes; one code conditions both groups."""
        return tuple(self.cond(z, prev_action) for z in (code if isinstance(code, tuple) else (code, code)))

    def cond(self, code: Tensor, prev_action: Tensor) -> Tensor:
        """code: shortcut_code's integer (signal index, step index); sum = concatenation then cond_proj's linear."""
        a = self.action(prev_action.clamp(min=0)) * (prev_action >= 0)[..., None]
        return self.cond_proj(self.signal_embed(code % (self.k_max + 1)) + self.step_embed(code // (self.k_max + 1)) + a)

    def embed(self, x, memory, fix: Tensor):
        """x = (p, g, v) [B, T, ...] -> tokens [B, T, n, W] and spatial RoPE angles. memory: the memory tokens, or with
        the spatial history (P1.5) the pair (memory tokens, record [B, T, 81, dim] through the previous frame), whose
        read is added to each periphery cell's token."""
        p, g, v = x
        record = None
        if isinstance(memory, tuple):
            memory, record = memory
        cells = window(fix)                                                  # [B, T, 9]
        pt = self.inp[0](p) + self.pos + self.kind[0]
        if record is not None:
            pt = pt + self.record_read(record).to(pt.dtype)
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
        streaming): 1D RoPE over frames. With spatial RoPE (AGENT.md decision 3 item 7) the `spatial` slowest bands, constant
        over the window, carry instead the last `spatial` phases of the place memory's learned location code at the
        frame's position pos [B, T, 2], plus each cell's learned camera offset, zero off the world cells; glimpse tokens
        their cells' (fix [B, T, 2]), lighting and memory tokens zero (Codex, 20261214_spatial_motion/spatial.py). Tokens:
        every frame token; with glimpse the 9 glimpse tokens; with fix None the physical tokens (the look pass)."""
        B, T = (pos if pos is not None else fix).shape[:2]
        time = (t.float()[..., None] * self.f_time).expand(B, T, -1)
        n = G if glimpse else N + (G if fix is not None else 0) + 1 + self.K
        if not self.spatial:
            return time[:, :, None].expand(-1, -1, n, -1)
        if pos is None:
            raise ValueError("Spatial RoPE needs each frame's position")
        loc, s = self.place.location, self.spatial
        ids = window(fix) if glimpse else torch.arange(N, device=pos.device)
        space = (loc.phase(pos)[..., -s:].unsqueeze(-2) + loc.psi[ids][..., -s:]) * loc.world[ids][..., None]
        if not glimpse:
            fine = [space.gather(-2, window(fix)[..., None].expand(-1, -1, -1, s))] if fix is not None else []
            space = torch.cat([space, *fine, space.new_zeros(B, T, 1 + self.K, s)], -2)
        return torch.cat([time[:, :, None, :-s].expand(-1, -1, n, -1), space], -1)

    def forward(self, x, code, prev_action, memory, fix, episode, valid, place=None, pos=None, hidden=None):
        """Chunked (training) form over T frames; returns the outputs x1_hat = (p, g, v). Temporal attention: a frame
        sees itself and the previous `window` frames of its own episode (valid ones). place: the place memory's reads,
        (layer, x) -> x (PlaceRun, or a teacher pass's PlaceRun.teacher). pos [B, T, 2]: the frames' positions (spatial
        RoPE). hidden: a list that receives the last block's tokens [B, T, NT + K, W] (the movement head's input)."""
        tok, ang = self.embed(x, memory, fix)
        c = self.conds(code, prev_action)
        win = self._window(tok.shape[1], episode, valid, tok.device)
        ang_t = self.time_angles(torch.arange(tok.shape[1], device=tok.device), pos, fix)
        for i, blk in enumerate(self.blocks):
            a = (ang_t, win, None, self.phys) if blk.temporal else (ang, None, None, self.phys)
            hook = None if place is None else (lambda z, i=i: place(i, z))
            if self.checkpoint and self.training:
                tok = checkpoint(lambda z, b=blk, a=a, h=hook: b(z, c, *a, place=h)[0], tok, use_reentrant=False)
            else:
                tok = blk(tok, c, *a, place=hook)[0]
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

    @torch.no_grad()
    def estimate(self, xc, xq, code, prev_action, memory, fix, episode, valid, pos=None):
        """Every frame's output given its real past in one chunked pass (P1.6's world-eye, C9-C11): stream c is the chunk
        in its context role, as forward() sees it; stream q holds each frame's own input at code[1], and its temporal
        window reads stream c's keys / values for the earlier frames and its own for the frame itself. Equal to forward()
        on each frame's window [xc's earlier frames, xq's frame] (tests); stream q's outputs."""
        (tc, ang), (tq, _) = self.embed(xc, memory, fix), self.embed(xq, memory, fix)
        cc, cq = self.conds(code[0], prev_action), self.conds(code[1], prev_action)
        win = self._window(tc.shape[1], episode, valid, tc.device)
        ang_t = self.time_angles(torch.arange(tc.shape[1], device=tc.device), pos, fix)
        for blk in self.blocks:
            if blk.temporal:
                tc, kv = blk(tc, cc, ang_t, win, None, self.phys)
                tq = blk(tq, cq, ang_t, win, None, self.phys, ctx=kv)[0]
            else:
                tc, tq = blk(tc, cc, ang, None, None, self.phys)[0], blk(tq, cq, ang, None, None, self.phys)[0]
        return self.head(tq, cq)

    def step(self, x, code, prev_action, memory, fix, cache: dict, keep=None, place=None, pos=None):
        """Streaming form for one frame per stream (T = 1) at frame position cache["t"]; cache["kv"] holds, per temporal
        layer, the keys / values of the previous <= `window` committed frames. Returns (outputs, kv of this frame);
        commit() appends them. With a list `keep`: every layer's keys / values of this frame (spatial: the physical
        tokens'), in block order, for glimpse_step. place: this frame's place-memory reads (PlaceStream). pos [B, 1, 2]: the
        frame's position (spatial RoPE)."""
        tok, ang = self.embed(x, memory, fix)
        c = self.conds(code, prev_action)
        ang_t = self.time_angles(torch.tensor(float(cache["t"]), device=tok.device), pos, fix)
        new, i = [], 0
        for n, blk in enumerate(self.blocks):
            hook = None if place is None else (lambda z, n=n: place(n, z))
            if blk.temporal:
                tok, kv = blk(tok, c, ang_t, None, cache["kv"][i], self.phys, place=hook)
                new.append(kv)
                if keep is not None:
                    keep.append(kv)
                i += 1
            else:
                tok, pkv = blk(tok, c, ang, None, None, self.phys, place=hook)
                if keep is not None:
                    keep.append(pkv)
        return self.head(tok, c), new

    def glimpse_step(self, g, code, prev_action, fix, cache: dict, kept, place=None, pos=None):
        """The glimpse tokens alone: the physical tokens never read them, so with the physical inputs and level held (the
        cascade's stage 2) their per-layer keys / values are those `kept` by one step(). Returns the glimpse output;
        equal to step()'s at the same inputs."""
        cells = window(fix)
        tok = self.inp[1](g) + self.pos[cells] + self.kind[1]
        ang = torch.cat([(cells % GRID)[..., None] * self.f_space, (cells // GRID)[..., None] * self.f_space], -1)
        c = self.cond(code, prev_action)
        ang_t = self.time_angles(torch.tensor(float(cache["t"]), device=tok.device), pos, fix, glimpse=True)
        i = j = 0
        for n, blk in enumerate(self.blocks):
            hook = None if place is None else (lambda z, n=n: place(n, z))
            if blk.temporal:
                tok, i, j = blk(tok, c, ang_t, None, cache["kv"][i], pkv=kept[j], place=hook)[0], i + 1, j + 1
            else:
                tok, j = blk(tok, c, ang, pkv=kept[j], place=hook)[0], j + 1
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


# ---- the place memory (AGENT.md decision 6, current form 12-03): World-T3's test-time-training stores (arXiv
# 2610.17434 Sec. 3.2.2, Eq. 2-6) keyed by stage A's learned location code, four stores each shared by two consecutive
# layers, read cell by cell through the learned correspondence and the support rule. Codex's line 11-29..12-02,
# fine-tuned into P1.5 as artifacts/experiments/20261202_t3_shared_stores (four-store arm): this is that computation,
# checked against it in artifacts/experiments/20261203_place_canonical. ----

SLOTS, NT = N + 1, N + G + 1      # value slots per frame (the 81 screen cells, each glimpse value added at its cell, and
                                  # lighting); percept tokens per frame (the belief's memory tokens follow them)


class Location(nn.Module):
    """Stage A's learned location code (20261125_place_memory), frozen: every stored key is made with it. A frame's
    phases are W x of its integrated sensed motion x; a sighting (a frame's world cell) adds the cell's learned camera
    offset psi; two sightings match by the mean cosine of their phase differences (Code.sim). `world`: the camera
    calibration's world cells."""

    def __init__(self, phases):
        super().__init__()
        self.register_buffer("W", torch.zeros(phases, 2))
        self.register_buffer("psi", torch.zeros(N, phases))
        self.register_buffer("world", torch.zeros(N, dtype=torch.bool))

    def phase(self, pos: Tensor) -> Tensor:
        with torch.autocast(pos.device.type, enabled=False):
            return pos.float() @ self.W.T

    def sightings(self, th: Tensor) -> Tensor:
        """Phases [..., PH] -> each world cell's code as (cos, sin) [..., world cells, 2 PH]."""
        loc = th[..., None, :] + self.psi[self.world]
        return torch.cat([loc.cos(), loc.sin()], -1)


class Store(nn.Module):
    """One store's writer (World-T3 Eq. 2-3): the pose key phi_K, the feature map W1 (phi = gelu(W1 k)), the value map
    phi_V, the write weight w (softplus of a linear map of the value, started at write_weight_init) and the prior
    readout W2^(0) (zero: an empty store reads nothing)."""

    def __init__(self, phases, width, c, m):
        super().__init__()
        self.phi_k = nn.Sequential(nn.Linear(2 * phases, m["pose_hidden"]), nn.GELU(), nn.Linear(m["pose_hidden"], m["key_dim"]))
        self.W1 = nn.Linear(m["key_dim"], m["features"], bias=False)
        self.phi_v = nn.Linear(width, c)
        self.w_head = nn.Linear(c, 1)
        nn.init.zeros_(self.w_head.weight)
        nn.init.constant_(self.w_head.bias, math.log(math.expm1(m["write_weight_init"])))
        self.W2_0 = nn.Parameter(torch.zeros(SLOTS * c, m["features"]))


@dataclass
class Aligned:
    """The aligned reads of a chunk (PlaceMemory.route): per row the reading frame (lane, time), its world cell dst and
    the donor's world cell src; per group (one read per lane, time and donor pose, sorted) the row's group, the lane
    bounds, the read time and the donor's phases."""
    lane: Tensor
    time: Tensor
    dst: Tensor
    src: Tensor
    group: Tensor
    bounds: list
    g_time: Tensor
    g_phase: Tensor


class PlaceMemory(nn.Module):
    """The stores' writers, each layer's read-in W_out and per-channel gate gamma (Eq. 6, gates at zero), the exact
    chunk solve and the cell-by-cell read (AGENT.md decision 6, items 2-5)."""

    def __init__(self, cfg):
        super().__init__()
        m, d = cfg["memory"], cfg["denoiser"]
        assert d["layers"] % m["stores"] == 0 and m["window"] == d["temporal_window"]
        self.c, self.lam, self.window, self.recent = m["value_channels"], m["lambda"], m["window"], m["recent"]
        self.null = m["null_score"]
        self.share = d["layers"] // m["stores"]                          # consecutive layers per store; the first writes
        self.location = Location(m["phases"])
        self.stores = nn.ModuleList([Store(m["phases"], d["width"], self.c, m) for _ in range(m["stores"])])
        self.read_in = nn.ModuleList([nn.Linear(self.c, d["width"], bias=False) for _ in range(d["layers"])])
        self.gate = nn.ParameterList([nn.Parameter(torch.zeros(d["width"])) for _ in range(d["layers"])])

    def feature(self, s, th):
        """Phases [..., PH] -> store s's key features phi [..., D] (fp32, outside autocast)."""
        st = self.stores[s]
        return F.gelu(st.W1(st.phi_k(torch.cat([th.cos(), th.sin()], -1))))

    def value(self, s, h, fix):
        """Hidden states [B, T, NT, W] -> values [B, T, SLOTS c]: phi_V per token, each glimpse token's added at its cell."""
        v = self.stores[s].phi_v(h)
        cells = v[:, :, :N].scatter_add(2, window(fix)[..., None].expand(-1, -1, -1, v.shape[-1]), v[:, :, N:N + G])
        return torch.cat([cells, v[:, :, N + G:NT]], 2).float().flatten(2)

    def weight(self, s, val):
        return F.softplus(self.stores[s].w_head(val.unflatten(-1, (SLOTS, self.c)).mean(2)))[..., 0] + 1e-4

    def tokens(self, m, fix):
        """Reads [B, T, SLOTS c] -> per percept token [B, T, NT, c] (a glimpse token reads its cell)."""
        m = m.unflatten(-1, (SLOTS, self.c))
        return torch.cat([m[:, :, :N], m[:, :, :N].gather(2, window(fix)[..., None].expand(-1, -1, -1, self.c)), m[:, :, N:]], 2)

    def inject(self, i, x, r):
        """World-T3 Eq. 6 at layer i: x <- x + gamma (.) W_out m on the percept tokens (the 9 of a glimpse-only pass)."""
        if x.shape[2] == G:
            return x + (self.gate[i] * self.read_in[i](r[:, :, N:N + G].to(x.dtype))).to(x.dtype)
        res = (self.gate[i] * self.read_in[i](r.to(x.dtype))).to(x.dtype)
        return torch.cat([x[:, :, :NT] + res, x[:, :, NT:]], 2)

    def empty(self, n, prefix, device):
        """The carried state of n streams with nothing written: per store the information-form covariance P (fp64: its
        eigenvalues span ~0.05..1 / lambda and repeated poses cancel) and Wd (Eq. 4's recursion run from a zero base:
        the readout is lambda W2^(0) P + Wd with the current W2^(0)); the store's episode; the frames pending a write,
        the last window + prefix (hidden states per store in bf16, fixation, position, validity, episode, write scale);
        and the sightings since the store's start (episode, time, position; episode -1 = none)."""
        S, D, E = len(self.stores), self.stores[0].W1.out_features, self.window + prefix
        width = self.read_in[0].out_features
        return {"P": (torch.eye(D, device=device, dtype=torch.float64) / self.lam).expand(n, S, D, D).contiguous(),
                "Wd": torch.zeros(n, S, SLOTS * self.c, D, device=device),
                "uid": torch.full((n,), -1, dtype=torch.long, device=device),
                "pend_h": torch.zeros(n, S, E, NT, width, device=device, dtype=torch.bfloat16),
                "pend_fix": torch.ones(n, E, 2, dtype=torch.long, device=device),
                "pend_pos": torch.zeros(n, E, 2, dtype=torch.long, device=device),
                "pend_ok": torch.zeros(n, E, dtype=torch.bool, device=device),
                "pend_uid": torch.full((n, E), -1, dtype=torch.long, device=device),
                "pend_scale": torch.ones(n, E, device=device),
                "seen": torch.full((n, 0, 4), -1, dtype=torch.long, device=device)}

    def solve(self, s, keys, vals, wts, wrote, euid, uid, valid, st, q, js):
        """Store s over a chunk, World-T3's Eq. 3-4 exactly in one factorisation (Codex's prefix solve,
        20261128_t3_eight_banks). Writes a = 0..E-1 (the pending frames, then the chunk's new ones), write a made at step
        a + 1 where `wrote`; frame j reads every write a + 1 <= j of its own episode. The writes form one
        observation-space system K = Phi P Phi^T + diag(1 / w), block-diagonal by episode; the leading blocks of its
        Cholesky factor factor every past-only system. keys [B, E, D], vals [B, E, dv], wts / wrote / euid [B, E]; uid /
        valid [B, L] of the reading frames; st the carried {P, Wd, uid}; q [B, L, D] the read keys. Returns the reads at
        q [B, L, dv], the state after step js (the next chunk's frame 0, detached) and the factors of the read at any
        key (read)."""
        W0, lam, dev = self.stores[s].W2_0, self.lam, keys.device
        Dm, E, L = keys.shape[2], keys.shape[1], uid.shape[1]
        Pc, Wdc = st["P"], st["Wd"]
        Wc = W0 @ (lam * Pc).float() + Wdc                               # the carried readout with the current prior
        cw, cr = euid == st["uid"][:, None], uid == st["uid"][:, None]   # writes / reads in the carried episode
        f = keys * wrote[..., None]
        f64 = f.double().transpose(1, 2)                                 # P phi in fp64 (fp32 made K indefinite)
        PH = torch.where(cw[:, None, :], Pc @ f64, f64 / lam)
        K = (f.double() @ PH) * (euid[:, :, None] == euid[:, None, :])
        K = 0.5 * (K + K.transpose(1, 2)) + torch.diag_embed(torch.where(wrote, 1 / wts, torch.ones_like(wts)).double())
        Lo, info = torch.linalg.cholesky_ex(K)
        if bool(info.any()):
            raise FloatingPointError(f"store {s}: innovation not positive definite")
        base = torch.where(cw[..., None], f @ Wc.transpose(1, 2), f @ W0.T)     # W_base(a) phi_a
        U = torch.linalg.solve_triangular(Lo, PH.transpose(1, 2), upper=False).transpose(1, 2)        # [B, D, E]
        R = torch.linalg.solve_triangular(Lo, ((vals - base) * wrote[..., None]).double(), upper=False)
        step, ext = torch.arange(L, device=dev), torch.arange(E, device=dev)
        vis = (ext[None, :] + 1 <= step[:, None])[None] & wrote[:, None, :] & (euid[:, None, :] == uid[:, :, None])
        m = torch.where(cr[..., None], q @ Wc.transpose(1, 2), q @ W0.T) + ((q @ U.float()) * vis) @ R.float()
        factors = {"base": W0, "carried": Wc, "use_carry": cr, "up": U.float(), "residual": R.float(), "visible": vis}
        with torch.no_grad():
            s_uid = torch.where(valid[:, js], uid[:, js], st["uid"])
            sel = wrote & (ext[None] + 1 <= js) & (euid == s_uid[:, None])
            Us = U * sel[:, None, :]
            cs = (s_uid == st["uid"])[:, None, None]
            Pn = torch.where(cs, Pc, torch.eye(Dm, device=dev, dtype=torch.float64) / lam) - Us @ Us.transpose(1, 2)
            Pn = 0.5 * (Pn + Pn.transpose(1, 2))
            W2n = torch.where(cs, Wc, W0.expand_as(Wc)) + (R * sel[..., None]).transpose(1, 2).float() @ U.transpose(1, 2).float()
            Wdn = W2n - W0 @ (lam * Pn).float()                          # Codex's update_values form, then the split
        return m * valid[..., None], {"P": Pn, "Wd": Wdn.detach(), "uid": s_uid}, factors

    def read(self, s, f, a: Aligned):
        """Store s read at the donor poses, at the donor cells' slots: one evaluation per (lane, time, donor) from the
        chunk's factors f (solve)."""
        q, out = self.feature(s, a.g_phase), []
        for lane, lo, hi in a.bounds:
            t, h = a.g_time[lo:hi], q[lo:hi]
            mix = (h @ f["up"][lane]) * f["visible"][lane, t]
            base = torch.where(f["use_carry"][lane, t, None], h @ f["carried"][lane].T, h @ f["base"].T)
            out.append(base + mix @ f["residual"][lane])
        return torch.cat(out).unflatten(-1, (SLOTS, self.c))[a.group, a.src]

    @torch.no_grad()
    @torch.autocast("cuda", enabled=False)                               # scores in fp32: bf16 changes the route
    def route(self, seen, uid, ts, pos, valid):
        """Decision 6 item 4 for the frames [B, L] (episode uid, time ts, position pos [B, L, 2], valid) given each
        stream's sightings since its store's start, seen [B, E, 4] (episode, time, position; episode -1 = none). Returns
        whether each frame's own pose was first seen at least window + 1 frames earlier (the native read is supported)
        [B, L], and the aligned reads (Aligned, or None): every world cell whose best match among the poses first seen in
        time and their world cells passes the null and is at least as good as every sighting of the last `recent`
        frames (exact ties route: 20261203_tie_rule). The bookkeeping runs for all streams at once, padded per stream:
        a host sync per stream and frame made the per-stream loop S1's bottleneck (20261216_s1_replay_speed). The scores
        keep their per-stream expressions and shapes, so the route is bit-identical to that loop."""
        loc, lag, dev, B = self.location, self.window + 1, seen.device, len(seen)
        cells, supported = loc.world.nonzero()[:, 0], torch.zeros_like(valid)
        keep = seen[..., 0] >= 0
        sb, e = torch.arange(B, device=dev)[:, None].expand_as(keep)[keep], seen[keep]   # sightings, stream-major
        qb, ql = valid.nonzero(as_tuple=True)                                            # frames, stream-major
        if not len(e) or not len(qb):
            return supported, None
        poses, inv = torch.unique(torch.cat([sb[:, None], e[:, [0, 2, 3]]], 1), dim=0, return_inverse=True)
        first = torch.full((len(poses),), torch.iinfo(torch.long).max, device=dev).scatter_reduce(0, inv, e[:, 1], "amin")
        pb = poses[:, 0]
        nU, nE, nQ = (torch.bincount(x, minlength=B) for x in (pb, sb, qb))
        mU, mE, mQ = torch.stack([nU.max(), nE.max(), nQ.max()]).tolist()
        iu, ie, iq = (torch.arange(len(x), device=dev) - (n.cumsum(0) - n)[x] for x, n in ((pb, nU), (sb, nE), (qb, nQ)))
        pad = lambda x, b, i, m: torch.zeros((B, m, *x.shape[1:]), dtype=x.dtype, device=dev).index_put_((b, i), x)
        P_ep, P_xy, P_first, P_ok = (pad(x, pb, iu, mU) for x in (poses[:, 1], poses[:, 2:], first, pb >= 0))
        S_ep, S_t, S_u, S_ok = (pad(x, sb, ie, mE) for x in (e[:, 0], e[:, 1], iu[inv], sb >= 0))
        Q_u, Q_t, Q_p, Q_l, Q_ok = (pad(x, qb, iq, mQ) for x in (uid[qb, ql], ts[qb, ql], pos[qb, ql], ql, qb >= 0))
        old = (P_ep[:, None] == Q_u[..., None]) & (P_first[:, None] <= Q_t[..., None] - lag) & P_ok[:, None] & Q_ok[..., None]
        near = ((S_ep[:, None] == Q_u[..., None]) & (S_t[:, None] < Q_t[..., None])
                & (S_t[:, None] >= Q_t[..., None] - self.recent) & S_ok[:, None])
        recent = torch.zeros((B, mQ, mU), device=dev).scatter_add_(2, S_u[:, None].expand(-1, mQ, -1), near.float()) > 0
        supported[qb, ql] = (old & (P_xy[:, None] == Q_p[:, :, None]).all(-1)).any(-1)[qb, iq]
        hb, hq = old.any(-1).nonzero(as_tuple=True)                    # frames with poses first seen in time
        if not len(hb) or not len(cells):
            return supported, None
        ends, nU = torch.stack([torch.bincount(hb, minlength=B).cumsum(0), nU]).tolist()
        found, w = [], len(cells)
        for b in range(B):
            q, U = hq[(ends[b - 1] if b else 0):ends[b]], nU[b]
            if not len(q):
                continue
            a, c = loc.sightings(loc.phase(Q_p[b, q])), loc.sightings(loc.phase(P_xy[b, :U]))   # [Q, w, 2 PH], [U, w, 2 PH]
            n = max(1, 2 ** 24 // (a.shape[0] * a.shape[1] * c.shape[1]))   # poses per block: the score's memory bounded
            val, src = zip(*[(a.flatten(0, 1) @ c[u:u + n].flatten(0, 1).T / loc.W.shape[0]).unflatten(0, a.shape[:2])
                             .unflatten(-1, (-1, c.shape[1])).max(-1) for u in range(0, len(c), n)])
            val, src = torch.cat(val, -1), torch.cat(src, -1)            # [Q, w, U]: the best world cell of each pose
            best, donor = val.masked_fill(~old[b, q, :U][:, None], -math.inf).max(-1)
            rival = val.masked_fill(~recent[b, q, :U][:, None], -math.inf).amax(-1)
            ok = (best.double() > self.null) & (best >= rival)
            found.append((torch.stack([torch.full_like(donor, b), Q_l[b, q, None].expand(-1, w), cells.expand_as(donor),
                                       cells[src.gather(-1, donor[..., None])[..., 0]], P_first[b, donor],
                                       P_xy[b, donor, 0], P_xy[b, donor, 1]], -1).flatten(0, 1), ok.flatten()))
        rows = torch.cat([r for r, _ in found])[torch.cat([k for _, k in found])]
        if not len(rows):
            return supported, None
        key, group = torch.unique(rows[:, [0, 1, 4]], dim=0, return_inverse=True)       # (lane, time, donor's first time)
        at = torch.full((len(key),), len(rows), device=dev).scatter_reduce(0, group, torch.arange(len(rows), device=dev), "amin")
        lanes, counts = torch.unique_consecutive(key[:, 0], return_counts=True)
        ends = counts.cumsum(0).tolist()
        bounds = [(l, e - c, e) for l, c, e in zip(lanes.tolist(), counts.tolist(), ends)]
        return supported, Aligned(rows[:, 0], rows[:, 1], rows[:, 2], rows[:, 3], group, bounds, key[:, 1],
                                  loc.phase(rows[at, 5:7]))

    def run(self, state, pos, ts, fix, uid, valid, prefix):
        return PlaceRun(self, state, pos, ts, fix, uid, valid, prefix)

    def chunk(self, s, h, run):
        """Store s at its writing layer inside a chunk's pass: writes the frames leaving the window (h [B, L, NT, W], this
        layer's hidden states after its attention, detached; the pending frames' from the carried state) and reads every
        frame cell by cell (decision 6 item 4). Returns the reads [B, L, SLOTS c]."""
        st, P, L = run.state, run.prefix, run.uid.shape[1]
        js, dev, joined = L - P, h.device, lambda a, b: torch.cat([a, b[:, P:]], 1)
        eh = joined(st["pend_h"][:, s].to(h.dtype), h)
        efix, epos, eok, euid = (joined(st["pend_" + k], v) for k, v in
                                 (("fix", run.fix), ("pos", run.pos), ("ok", run.valid), ("uid", run.uid)))
        with torch.autocast(dev.type, enabled=False):
            keys, q = self.feature(s, self.location.phase(epos)), self.feature(s, self.location.phase(run.pos))
        vals = self.value(s, eh, efix)                                   # under the pass's autocast, as the layer
        with torch.autocast(dev.type, enabled=False):
            wts = self.weight(s, vals) * (1 if run.scale is None else joined(st["pend_scale"], run.scale))
            nxt = torch.arange(eh.shape[1], device=dev) + 1              # the step that writes pending frame a
            j = nxt.clamp(max=L - 1)
            wrote = eok & (nxt < L)[None] & run.valid[:, j] & (run.uid[:, j] == euid)
            m, run.snaps[s], f = self.solve(s, keys, vals, wts, wrote, euid, run.uid, run.valid,
                                            {"P": st["P"][:, s], "Wd": st["Wd"][:, s], "uid": st["uid"]}, q, js)
            m = m.unflatten(-1, (SLOTS, self.c))
            if run.aligned is not None:
                a = run.aligned
                m = m.clone()
                m[a.lane, a.time, a.dst] = self.read(s, f, a)
        empty = (q @ self.stores[s].W2_0.T).unflatten(-1, (SLOTS, self.c))   # under the pass's autocast, as trained
        run.pend[s] = h[:, js - self.window:].detach().to(torch.bfloat16)
        return torch.where(run.unsupported[..., None], empty, m).flatten(-2)


class PlaceReads:
    """Per-store read tokens [B, T, NT, c] that each layer adds through its own read-in (Eq. 6)."""
    scale = None

    def __init__(self, mem, reads):
        self.mem, self.reads = mem, reads

    def __call__(self, i, x):
        return self.mem.inject(i, x, self.reads[i // self.mem.share])

    def teacher(self, rows):
        """The bootstrap teacher passes' reads: these rows', detached."""
        return PlaceReads(self.mem, {s: r[rows].detach() for s, r in self.reads.items()})


class PlaceRun(PlaceReads):
    """A chunk of streams [B, L] (the first `prefix` frames context only) through the place memory, in the training
    pass or in its context role (place_context): the route and support first, from the carried sightings and the
    chunk's own; then each store is written and read once, at its writing layer, from that pass's hidden states (the
    one-pass writer), outside any activation-checkpoint replay. `scale` [B, L]: the write weights' scale (training:
    each frame's physical ramp weight; None in the context role)."""

    def __init__(self, mem, state, pos, ts, fix, uid, valid, prefix):
        super().__init__(mem, {})
        self.state, self.pos, self.ts, self.fix, self.uid, self.valid, self.prefix = state, pos, ts, fix, uid, valid, prefix
        self.snaps, self.pend = {}, {}
        new = torch.cat([uid[..., None], ts[..., None], pos], -1)[:, prefix:].masked_fill(~valid[:, prefix:, None], -1)
        self.seen = torch.cat([state["seen"], new], 1)
        supported, self.aligned = mem.route(self.seen, uid, ts, pos, valid)
        self.unsupported = (valid & ~supported)[..., None] & F.pad(mem.location.world, (0, 1))   # lighting: not world
        if self.aligned is not None:
            self.unsupported[self.aligned.lane, self.aligned.time, self.aligned.dst] = False

    def __call__(self, i, x):
        s = i // self.mem.share
        if s not in self.reads:
            with torch.autograd.graph.saved_tensors_hooks(torch.Tensor.detach, lambda t: t):
                self.reads[s] = self.mem.tokens(self.mem.chunk(s, x[:, :, :NT].detach(), self), self.fix)
        return super().__call__(i, x)

    def next_state(self):
        """The state after the chunk's frame L - P - 1 (the next chunk starts at frame L - P), detached; the sightings
        kept are those of the episodes still pending."""
        S, tail = len(self.mem.stores), slice(self.uid.shape[1] - self.prefix - self.mem.window, None)
        keep = (self.seen[..., :1] == self.uid[:, None, tail]).any(-1) & (self.seen[..., 0] >= 0)
        order = torch.sort((~keep).int(), dim=1, stable=True).indices
        seen = self.seen.gather(1, order[..., None].expand(-1, -1, 4))[:, :int(keep.sum(1).max())]
        seen = seen.masked_fill(~keep.gather(1, order)[:, :seen.shape[1], None], -1)
        return {"P": torch.stack([self.snaps[s]["P"] for s in range(S)], 1),
                "Wd": torch.stack([self.snaps[s]["Wd"] for s in range(S)], 1), "uid": self.snaps[0]["uid"],
                "pend_h": torch.stack([self.pend[s] for s in range(S)], 1), "pend_fix": self.fix[:, tail],
                "pend_pos": self.pos[:, tail], "pend_ok": self.valid[:, tail], "pend_uid": self.uid[:, tail],
                "pend_scale": torch.ones_like(self.ts[:, tail], dtype=torch.float32) if self.scale is None else self.scale[:, tail],
                "seen": seen}


def place_put(state, rows, new):
    """A microbatch's new place-memory state written back into every stream's (the sightings re-padded)."""
    n = max(state["seen"].shape[1], new["seen"].shape[1])
    pad = lambda z: F.pad(z, (0, 0, 0, n - z.shape[1]), value=-1)
    state["seen"] = pad(state["seen"])
    for k, v in new.items():
        state[k][rows] = pad(v) if k == "seen" else v
    state["seen"] = state["seen"][:, :int((state["seen"][..., 0] >= 0).sum(1).max())]


class PlaceStream(PlaceReads):
    """The place memory of live or dreamed streams, one frame at a time (decision 6; the controlled dreams' Stream,
    20261130_t3_integrated/dream.py): read() writes the frame leaving the window and reads this one cell by cell; the
    denoiser's passes add the reads; during the context pass (context_pass) the writing layers' hidden states are kept
    and commit() makes them a pending write. fork(): copy-on-write, for dreams (real entries never change)."""

    def __init__(self, mem, n, device):
        super().__init__(mem, {})
        self._prior = torch.stack([store.W2_0.detach() for store in mem.stores])
        self._prior_stamp = self._prior_versions()
        width = self._prior.shape[-1]
        self._initial_precision = torch.eye(width, dtype=torch.float64, device=device) / mem.lam
        self.P = self._initial_precision.expand(n, len(mem.stores), width, width)
        self.W = self._prior.expand(n, -1, -1, -1)
        self.uid = torch.full((n,), -1, dtype=torch.long, device=device)
        self.seen = torch.empty((n, 0, 4), dtype=torch.long, device=device)
        self.pending, self.capture, self.values = [], None, None

    def _prior_versions(self):
        # Inference tensors created inside inference_mode have no version counter.
        try:
            return tuple((id(store.W2_0), store.W2_0._version) for store in self.mem.stores)
        except RuntimeError:
            return None

    def _sync_prior(self):
        stamp = self._prior_versions()
        if stamp is not None and stamp == self._prior_stamp:
            return
        current = torch.stack([store.W2_0.detach() for store in self.mem.stores])
        if stamp is not None or not torch.equal(current, self._prior):
            self.W = self.W + (current - self._prior) @ (self.mem.lam * self.P).float()
        self._prior, self._prior_stamp = current, stamp

    @property
    @torch.no_grad()
    def Wd(self):
        """Data-only component in the chunk solver's state convention, for diagnostics."""
        with torch.autocast(self.P.device.type, enabled=False):
            return self.W - self._prior @ (self.mem.lam * self.P).float()

    def fork(self):
        z = copy.copy(self)
        z.pending = list(self.pending)
        return z

    @torch.no_grad()
    def read(self, pos, ts, uid, fix):
        """Apply the eligible write by rank-one RLS and read the current view and its aligned donors."""
        mem = self.mem
        self.frame = pos, ts, uid
        leaving = self.pending.pop(0) if len(self.pending) > mem.window else None
        supported, aligned = mem.route(self.seen, uid, ts, pos, torch.ones_like(uid, dtype=torch.bool))
        unsupported = (~supported)[..., None] & F.pad(mem.location.world, (0, 1))
        with torch.autocast(pos.device.type, enabled=False):
            self._sync_prior()
            reset = self.uid != uid[:, 0]
            if bool(reset.any()):
                self.P = torch.where(reset[:, None, None, None], self._initial_precision, self.P)
                self.W = torch.where(reset[:, None, None, None], self._prior, self.W)
            if leaving is not None:
                keys, values, weights = (torch.stack(column, 1).squeeze(2) for column in zip(*leaving[0]))
                valid = (leaving[1] == uid)[:, 0]
                pk = (self.P @ keys.double()[..., None]).squeeze(-1)
                scale = (weights.double().reciprocal() + (keys.double() * pk).sum(-1)).rsqrt() * valid[:, None]
                # P' = P - hhᵀ. Factoring the gain symmetrically preserves FP64 covariance symmetry.
                h = pk * scale[..., None]
                residual = (values - (self.W @ keys[..., None]).squeeze(-1)) * scale.float()[..., None]
                self.W = torch.baddbmm(self.W.flatten(0, 1), residual.flatten(0, 1)[:, :, None],
                                       h.float().flatten(0, 1)[:, None, :]).reshape_as(self.W)
                self.P = torch.baddbmm(self.P.flatten(0, 1), h.flatten(0, 1)[:, :, None],
                                       h.flatten(0, 1)[:, None, :], alpha=-1).reshape_as(self.P)
            self.uid = uid[:, 0]
            phase = mem.location.phase(pos)[:, 0]
            query = torch.stack([mem.feature(s, phase) for s in range(len(mem.stores))], 1)
            reads = (self.W @ query[..., None]).squeeze(-1).transpose(0, 1).unflatten(-1, (SLOTS, mem.c))
            if aligned is not None:
                donor = torch.stack([mem.feature(s, aligned.g_phase) for s in range(len(mem.stores))])
                blocks = [torch.bmm(donor[:, lo:hi], self.W[lane].transpose(1, 2))
                          for lane, lo, hi in aligned.bounds]
                cells = torch.cat(blocks, 1).unflatten(-1, (SLOTS, mem.c))
                reads[:, aligned.lane, aligned.dst] = cells[:, aligned.group, aligned.src]
                unsupported[aligned.lane, aligned.time, aligned.dst] = False
        # Unsupported cells use the native prior at the caller's autocast precision.
        empty = torch.bmm(query.transpose(0, 1), self._prior.transpose(1, 2)).unflatten(-1, (SLOTS, mem.c))
        reads = torch.where(unsupported[:, 0][None, :, :, None], empty, reads)
        self.values = [value.flatten(-2)[:, None] for value in reads.unbind(0)]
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


@torch.no_grad()
def place_context(den: "Denoiser", x, prev_action, memory, fix, episode, valid, run: PlaceRun, cfg, gen=None, pos=None):
    """A chunk in its context role through the place memory (decision 6 item 5, as in life and dreams; the experiments'
    high-signal writer): one fresh draw to the context signal level, labelled at the finest step, writes the stores
    with unscaled weights. Returns run, whose reads every scored pass of the chunk's frames then adds."""
    k, tc = den.k_max, cfg["edm"]["shortcut"]["context_signal"]
    noise = tuple(torch.randn(z.shape, device=z.device, generator=gen) for z in x)
    zc = tuple(((1 - tc / k) * n + tc / k * z.float()).to(z.dtype) for n, z in zip(noise, x))
    code = torch.full(tuple(valid.shape), shortcut_code(tc, k.bit_length() - 1, k), device=valid.device, dtype=torch.long)
    den(zc, (code, code), prev_action, memory, fix, episode, valid, run, pos=pos)
    return run


# ---- shortcut forcing (P1-F4): Dreamer 4 (2509.24527) eq. 6-8 and section 3.2, as implemented by both public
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


def shortcut_loss(den: Denoiser, x0, prev_action, memory, fix, episode, valid, sc, bootstrap, start, levels=None, noise=None,
                  place=None, pos=None, hidden=None):
    """LOSSES G1, shortcut forcing, per frame [B, T] (mean over each frame's percept scalars, every scalar equal; ramp
    weight w(tau) = 0.9 tau + 0.1 per element at its group's level). Rows `bootstrap` [B] bool train the self-consistency
    (bootstrap) term at a coarser step, the others the flow term at the finest step; before the bootstrap start (start
    False) the bootstrap rows contribute 0, as in both reimplementations. Physical (p, v) and glimpse levels are drawn
    independently (decision 1). levels / noise (tests): ((signal, step) per group, z0 per part). place: the chunk's
    PlaceRun, written from this pass with each frame's write weight scaled by its physical ramp weight (the one-pass
    writer); the bootstrap teacher passes read the same reads, detached. pos: the frames' positions (spatial RoPE).
    hidden: a list that receives the scored pass's last-block tokens and each frame's physical ramp weight [B, T] (the
    movement head reads them as the store writes them; the teacher passes add nothing)."""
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
    out = den(zt, code(*zip(*levels)), prev_action, memory, fix, episode, valid, *([] if place is None else [place]), pos=pos,
              hidden=hidden)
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
        mem = tuple(sub(m).detach() for m in memory) if isinstance(memory, tuple) else sub(memory).detach()
        args = (sub(prev_action), mem, sub(fix), sub(episode), sub(valid), *([] if place is None else [place.teacher(r)]))
        kw = {"pos": None if pos is None else sub(pos)}
        with torch.no_grad():
            h1 = den(tuple(z.to(t.dtype) for z, t in zip(zr, zt)), code(*zip(*half)), *args, **kw)
            b1 = tuple((h.float() - z) / _bcast(1 - t, z) for h, z, t in zip(h1, zr, tr))
            dh = _parts(tuple(2.0 ** -(l[1].float()) for l in half))     # d / 2 per part
            z1 = tuple(z + b * _bcast(d, z) for z, b, d in zip(zr, b1, dh))
            h2 = den(tuple(z.to(t.dtype) for z, t in zip(z1, zt)), code(*zip(*plus)), *args, **kw)
            b2 = tuple((h.float() - z) / _bcast(1 - t - d, z) for h, z, t, d in zip(h2, z1, tr, dh))
            target = tuple((a + b) / 2 for a, b in zip(b1, b2))
        vhat = tuple((sub(o).float() - z) / _bcast(1 - t, z) for o, z, t in zip(out, zr, tr))
        boot = per_frame([_bcast(wt * (1 - t) ** 2, z) * (v - g) ** 2 for v, g, z, t, wt in zip(vhat, target, zr, tr, wr)])
        loss = loss.index_put((r.nonzero()[:, 0],), boot)
    return loss


def shortcut_ladder(cfg):
    """The sampler's K = edm.sampler.steps evaluations (a power of two <= k_max, Dreamer 4: 4): (signal index, tau)
    from tau = 0, the step index log2 K, the step size 1 / K."""
    k, K = cfg["edm"]["shortcut"]["k_max"], cfg["edm"]["sampler"]["steps"]
    assert K >= 1 and K & (K - 1) == 0 and K <= k, f"shortcut sampler steps {K} must be a power of two <= k_max {k}"
    return [(i * (k // K), i / K) for i in range(K)], K.bit_length() - 1, 1 / K


def sample(den: Denoiser, shapes, prev_action, memory, fix, cache, cfg, gen=None, choose=None, place=None, pos=None):
    """One frame per stream, Dreamer 4's sampler (nicklashansen sample_one_timestep_packed): from pure noise, K
    evaluations at the step size 1 / K, z <- z + (x1_hat - z) / (1 - tau) d (the last lands on x1_hat), x1_hat clipped
    to its data range. These evaluations never commit to the cache; the finished frame then enters the context once
    (context_pass). The cascade of decision 1: periphery and lighting first (the glimpse tokens, which they never read,
    held at a placeholder), then the glimpse given them, slightly corrupted to the context signal level and labelled at
    the finest step; `choose(p, v) -> fix` may set the fixation between the two stages (TEACHING 14), and is then
    returned beside the frame. place: the frame's place-memory reads (PlaceStream, after its read()). pos [B, 1, 2]: the
    frame's position (spatial RoPE): awake the sensed one, in a dream the sampled one."""
    ladder, e, d = shortcut_ladder(cfg)
    kw = {"pos": pos, **({} if place is None else {"place": place})}
    m0 = memory[0] if isinstance(memory, tuple) else memory             # P1.5: (memory tokens, spatial history)
    k, dev, B = den.k_max, m0.device, m0.shape[0]
    clamp = cfg["perception"]["periphery"]["tanh_clamp"]
    randn = lambda shp: torch.randn(shp, device=dev, generator=gen)
    code = lambda s_, e_: torch.full((B, 1), shortcut_code(s_, e_, k), device=dev)
    move = lambda z, x, tau: z + (x.float().clamp(-clamp, clamp) - z) / (1 - tau) * d
    p, v = randn((B, 1, *shapes[0])), randn((B, 1, *shapes[2]))
    g0 = torch.zeros((B, 1, *shapes[1]), device=dev)                   # never read by the physical tokens
    for s_, tau in ladder:
        out, _ = den.step((p, g0, v), code(s_, e), prev_action, memory, fix, cache, **kw)
        p, v = move(p, out[0], tau), move(v, out[2], tau)
    chosen = choose(p, v) if choose is not None else None
    fix = fix if chosen is None else chosen
    if place is not None:
        place.look(fix)
    tc = cfg["edm"]["shortcut"]["context_signal"]
    pc, vc = ((1 - tc / k) * randn(t.shape) + tc / k * t for t in (p, v))
    g, kept = randn((B, 1, *shapes[1])), []
    for i, (s_, tau) in enumerate(ladder):
        if i == 0:                                                       # one full pass keeps the physical keys / values
            xg = den.step((pc, g, vc), (code(tc, k.bit_length() - 1), code(s_, e)), prev_action, memory, fix, cache, kept,
                          **kw)[0][1]
        else:                                                            # then the 9 glimpse tokens alone
            xg = den.glimpse_step(g, code(s_, e), prev_action, fix, cache, kept, **kw)
        g = move(g, xg, tau)
    return (p, g, v) if chosen is None else ((p, g, v), fix)


def context_noise(parts, tau, gen=None):
    """Dreamer 4's slightly corrupted past input: one fresh draw at signal level tau per part."""
    return tuple((1 - tau) * torch.randn(x.shape, device=x.device, generator=gen) + tau * x for x in parts)


def context_pass(den: Denoiser, x, prev_action, memory, fix, cache, cfg, gen=None, place=None, prepared=None, pos=None):
    """Enter a finished frame into the context once (STEP_SPEC 7): Dreamer 4's past inputs "slightly corrupted", one
    fresh draw to the context signal level, labelled at the finest step; one pass in its context role writes its keys
    / values. Returns the new cache. place (PlaceStream): the pass also gives the frame's pending place-memory write.
    prepared: that draw, made by a caller that needs it too (an arm's denoiser record reads the same sample). pos: the
    frame's position (spatial RoPE)."""
    k = den.k_max
    tau = cfg["edm"]["shortcut"]["context_signal"] / k
    xs = context_noise(x, tau, gen) if prepared is None else prepared
    code = torch.full((x[0].shape[0], 1), shortcut_code(cfg["edm"]["shortcut"]["context_signal"], k.bit_length() - 1, k),
                      device=x[0].device)
    if place is not None:
        place.look(fix)
        place.capture = [None] * len(place.mem.stores)
    _, new = den.step(xs, code, prev_action, memory, fix, cache, pos=pos, **({} if place is None else {"place": place}))
    if place is not None:
        place.commit()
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
    """Discretised logistic NLL (PixelCNN++, one component, log-scale floor -7) of uint8 pixels, nats per pixel."""
    y = pixels.float() / 127.5 - 1
    lo = torch.where(pixels == 0, torch.full_like(y, -math.inf), y - 1 / 255)
    hi = torch.where(pixels == 255, torch.full_like(y, math.inf), y + 1 / 255)
    return -log_bin_prob(lo, hi, mean.float(), log_s.float().clamp(min=-7))


class PixelDecoder(nn.Module):
    """Per-cell pixel likelihood shared by TSP and the fovea reconstruction: mean from a per-cell feature, scale from
    the lighting latent and the cell's screen position only (PERCEPTION, TSP noise model)."""

    def __init__(self, cfg):
        super().__init__()
        h, dv = cfg["heads"]["pixel_decoder"], cfg["perception"]["lighting"]["dim"]
        self.cell = nn.Embedding(N, h["position_dim"])
        n = cfg["perception"].get("cell", CELL)                          # cell size in px (Craftax 7)
        self.mean = mlp([h["hidden"], h["hidden"], n * n * 3])
        self.scale = mlp([dv + h["position_dim"], h["hidden"], n * n * 3])

    def forward(self, feat: Tensor, v: Tensor, cells: Tensor):
        vv = v.unsqueeze(-2).expand(*cells.shape, v.shape[-1])
        return self.mean(feat), self.scale(torch.cat([vv, self.cell(cells)], -1))


class TSP(nn.Module):
    """Trans-saccadic prediction: the glimpse cells' pixels from (predicted belief, periphery tokens of the window, v)
    before the glimpse is read. Also the fovea reconstruction adapter (glimpse tokens, v). Forecast mode (P1-F5,
    heads.forecast): p = v = None, both replaced by one learned mask vector, so only the belief predicted before the
    frame and the window's positions are read."""

    def __init__(self, cfg):
        super().__init__()
        h, pc = cfg["heads"]["pixel_decoder"], cfg["perception"]
        dp, dg, dv = pc["periphery"]["token_dim"], pc["fovea"]["token_dim"], pc["lighting"]["dim"]
        self.cell = nn.Embedding(N, h["position_dim"])
        self.belief = nn.Linear(cfg["belief"]["width"], h["belief_dim"])
        self.tsp = nn.Sequential(mlp([dp + dv + h["position_dim"] + h["belief_dim"], h["hidden"], h["hidden"]]), nn.GELU())
        self.rec = nn.Sequential(mlp([dg + dv + h["position_dim"], h["hidden"], h["hidden"]]), nn.GELU())
        self.split = (dp, dv)
        fc = cfg["heads"].get("forecast")
        if fc and not fc.get("tokens") and fc.get("tsp", True):          # the token forecast replaces this mode; tsp: false drops it
            self.mask = nn.Parameter(torch.zeros(dp + dv))                # zero init: no random draw

    def predict(self, belief, p, v, cells):
        if p is None:                                                    # forecast mode: nothing of the frame itself
            dp, dv = self.split
            pw = self.mask[:dp].expand(*cells.shape, dp)
            v = self.mask[dp:].expand(*belief.shape[:-1], dv)
        else:
            pw = torch.gather(p, -2, cells[..., None].expand(*cells.shape, p.shape[-1]))
        ctx = torch.cat([v, self.belief(belief)], -1).unsqueeze(-2).expand(*cells.shape, -1)
        return self.tsp(torch.cat([pw, self.cell(cells), ctx], -1))

    def reconstruct(self, g, v, cells):
        return self.rec(torch.cat([g, self.cell(cells), v.unsqueeze(-2).expand(*cells.shape, v.shape[-1])], -1))


class ChangeMap(nn.Module):
    """Two comparison probabilities at EVERY screen cell: identity and dominant translation.
    Both percepts and predicted belief are inputs. The previous 3x3 neighbourhood accommodates correspondence;
    no semantic region is excluded and no fixed region chooses a comparison mode."""

    def __init__(self, cfg):
        super().__init__()
        h, dp = cfg["heads"]["change_map"], cfg["perception"]["periphery"]["token_dim"]
        self.cell = nn.Embedding(N, h["position_dim"])
        self.belief = nn.Linear(cfg["belief"]["width"], h["belief_dim"])
        self.net = mlp([10 * dp + h["position_dim"] + h["belief_dim"], h["hidden"], h["hidden"], 2])

    def forward(self, p_prev, p, belief):
        lead = p.shape[:-2]
        grid = p_prev.reshape(-1, GRID, GRID, p.shape[-1]).permute(0, 3, 1, 2)
        nb = F.unfold(grid, 3, padding=1).flatten(2).transpose(1, 2)
        x = torch.cat([p.reshape(-1, N, p.shape[-1]), nb, self.cell.weight.expand(len(nb), -1, -1),
                       self.belief(belief).reshape(-1, 1, self.belief.out_features).expand(-1, N, -1)], -1)
        return self.net(x).reshape(*lead, GRID, GRID, 2)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # Historical checkpoints remain readable for generation. Only this auxiliary's absent position rows are
        # initialized; existing weights are preserved. Old target arrays are separately rejected by training.
        key = prefix + "cell.weight"
        if key in state_dict and state_dict[key].shape == (7 * GRID, self.cell.embedding_dim):
            old = state_dict[key]
            state_dict[key] = torch.cat([old, old.new_zeros(N - len(old), old.shape[1])])
        for name in ("net.4.weight", "net.4.bias"):
            key = prefix + name
            if key in state_dict and state_dict[key].shape[0] == 1:
                state_dict[key] = state_dict[key].repeat_interleave(2, dim=0)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)


class Outcome(nn.Module):
    """Reward: a categorical over uniform bins of symlog(r) (LOSSES G3, revised 10-27: the discretised logistic mixture's
    tail gradients, ~1 / scale, dominated the clipped update); a sampled bin decodes to the train-split mean of its
    rewards (buffer bin_value). Continuation: Bernoulli given (belief, percept, reward)."""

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
        if cfg["heads"].get("forecast"):
            self.mask = nn.Parameter(torch.zeros(W))                      # forecast mode's percept stand-in, no draw
        n = (cfg["heads"].get("forecast") or {}).get("reward_distances", 1)
        if n > 1:                                                        # Dreamer 4 MTP (Eq. 9): one output layer per further
            with torch.random.fork_rng(devices=[]):                      # distance, its own draws (every other parameter and
                torch.random.default_generator.manual_seed(cfg["heads"]["forecast"]["reward_init_seed"])   # the RNG keep F5's)
                self.ahead = nn.ModuleList(nn.Linear(h["hidden"], self.bins) for _ in range(n - 1))

    def ahead_logp(self, h: Tensor, r: Tensor, d: int) -> Tensor:
        """Forecast mode at distance d >= 2: log P(bin of r) from that distance's output layer (distance 1 keeps the
        reactive head's layer, as in F5)."""
        return self.ahead[d - 2](h).float().log_softmax(-1).gather(-1, self.bin_of(r)[..., None])[..., 0]

    def features(self, belief, embed):
        """embed = None is the forecast mode (P1-F5): the outcome from the belief predicted before the percept."""
        embed = self.mask.to(belief.dtype).expand_as(belief) if embed is None else embed
        return self.trunk(torch.cat([belief, embed], -1))

    def bin_of(self, r: Tensor) -> Tensor:
        """The LOSSES G3 bin of a raw reward (as saccade.eval.calib.reward_bin)."""
        lo, hi = self.edges[0], self.edges[-1]
        return ((SYMLOG(r.float()) - lo) / (hi - lo) * self.bins).floor().long().clamp(0, self.bins - 1)

    def bin_logp(self, h: Tensor) -> Tensor:
        """log P(bin) for every bin [..., bins]."""
        return self.reward(h).float().log_softmax(-1)

    def reward_logp(self, h: Tensor, r: Tensor) -> Tensor:
        return self.bin_logp(h).gather(-1, self.bin_of(r)[..., None])[..., 0]

    def sample_reward(self, h: Tensor, gen=None) -> Tensor:
        k = torch.multinomial(self.bin_logp(h).exp().reshape(-1, self.bins), 1, generator=gen).reshape(h.shape[:-1])
        return self.bin_value[k]

    def cont_logit(self, h: Tensor, r: Tensor) -> Tensor:
        return self.cont(torch.cat([h, SYMLOG(r.float())[..., None].to(h.dtype)], -1))[..., 0]


class TokenForecast(nn.Module):
    """Change-form forecast of every periphery token (heads.forecast.tokens; 20261113_token_forecast_gate, round 3):
    the change from frame t - 1's observed tokens to frame t's, from the belief predicted before frame t and the
    cell's position. The caller adds the observed tokens. Training-only."""

    def __init__(self, cfg):
        super().__init__()
        h = cfg["heads"]["forecast"]["tokens"]
        self.cell = nn.Embedding(N, h["position_dim"])
        self.belief = nn.Linear(cfg["belief"]["width"], h["belief_dim"])
        self.net = nn.Sequential(mlp([h["position_dim"] + h["belief_dim"], h["hidden"], h["hidden"]]), nn.GELU(),
                                 nn.Linear(h["hidden"], cfg["perception"]["periphery"]["token_dim"]))

    def forward(self, belief: Tensor) -> Tensor:                         # [..., W] -> [..., 81, token_dim]
        lead = belief.shape[:-1]
        return self.net(torch.cat([self.cell.weight.expand(*lead, -1, -1),
                                   self.belief(belief).unsqueeze(-2).expand(*lead, N, -1)], -1))


class Harmoniser(nn.Module):
    """HarmonyDream: sum over groups of L_g / sigma_g + log(1 + sigma_g), sigma_g learned (LOSSES principle 4). With a
    fixed-point rate (P1.5, user 11-16; the learned sigma was rate-limited, 10-31 / 11-16): sigma_g is set, at every
    training call, to the objective's stationary point for the group's running mean loss mu_g, sigma^2 = mu (1 + sigma)
    (HarmonyDream App. B), mu_g an exponential running mean at that rate (DreamerV3's normalisers: rate 0.01,
    danijar/dreamerv3 configs.yaml), started at the first loss; no gradient reaches sigma."""

    def __init__(self, groups, init_sigma, fixed_point_rate=None):
        super().__init__()
        self.groups, self.rate = list(groups), fixed_point_rate
        init = torch.full((len(self.groups),), math.log(init_sigma))
        if fixed_point_rate is None:
            self.log_sigma = nn.Parameter(init)
        else:
            self.register_buffer("log_sigma", init)
            self.register_buffer("mu", torch.full((len(self.groups),), float("nan")))

    def forward(self, losses: dict) -> Tensor:
        if self.rate is not None and self.training:
            with torch.no_grad():
                loss = torch.stack([losses[g].detach().float() for g in self.groups])
                mu = torch.where(torch.isnan(self.mu), loss, (1 - self.rate) * self.mu + self.rate * loss)
                self.mu.copy_(mu)
                self.log_sigma.copy_(((mu + (mu * mu + 4 * mu).sqrt()) / 2).log())
        s = self.log_sigma.exp()
        return sum(losses[g] / s[i] + torch.log1p(s[i]) for i, g in enumerate(self.groups))


class Record(nn.Module):
    """Spatial history (P1.5, user 11-16; 20261116_temporal_memory, tests 2-3): per periphery cell, a fixed S4D-Lin
    record of every channel of its own coarse token (Gu et al. 2022, S4D: A_n = -1/2 + i pi n for n < modes, B = 1,
    the S4D listing's bilinear step at dt), reset at episode starts; features = real then imaginary parts (channel-major,
    then mode). Built from stop-gradient tokens: a denoiser input (LOSSES principle 7a). No parameters.
    P1.6 (user 11-20, G1: "write where you look"): with `fovea_modes`, a second group records the glimpse canvas the
    belief reads (each fixated cell's fine token, zero elsewhere) on the first fovea_modes modes of the same basis; the
    input is the periphery token and the canvas side by side (`input`), the features the two groups' in turn."""

    def __init__(self, cfg):
        super().__init__()
        r = cfg["record"]
        for name, m in (("", r["modes"]), ("_f", r.get("fovea_modes", 0))):
            n = torch.arange(m, dtype=torch.float64)
            A, dt = torch.complex(torch.full_like(n, -0.5), math.pi * n), r["dt"]
            self.register_buffer("a" + name, ((1 + dt * A / 2) / (1 - dt * A / 2)).to(torch.complex64), persistent=False)
            self.register_buffer("b" + name, (dt / (1 - dt * A / 2)).to(torch.complex64), persistent=False)
        self.channels = cfg["perception"]["periphery"]["token_dim"]
        self.fovea = cfg["perception"]["fovea"]["token_dim"] if r.get("fovea_modes") else 0   # the canvas's channels
        self.dim = self.size(cfg)

    @staticmethod
    def size(cfg, coarse=False) -> int:
        """Features per cell: the periphery group's, plus the fovea group's unless `coarse`."""
        r, pc = cfg["record"], cfg["perception"]
        return 2 * (pc["periphery"]["token_dim"] * r["modes"] + (0 if coarse else pc["fovea"]["token_dim"] * r.get("fovea_modes", 0)))

    def zero(self, batch: int, device=None) -> Tensor:
        return torch.zeros(batch, N, self.dim, device=device or self.a.device)

    def input(self, p: Tensor, g: Tensor | None = None, fix: Tensor | None = None) -> Tensor:
        """The record's input per cell: the periphery tokens p [.., 81, C]; with the fovea group, the glimpse tokens g
        [.., 9, Cg] placed at their fixation's window beside them (zero elsewhere) -> [.., 81, C + Cg]."""
        if not self.fovea:
            return p
        assert g is not None and fix is not None, "a record with the fovea group reads the glimpse and its fixation"
        cells = window(fix)
        canvas = g.new_zeros(*g.shape[:-2], N, g.shape[-1]).scatter(-2, cells[..., None].expand_as(g), g)
        return torch.cat([p, canvas.to(p.dtype)], -1)

    @torch.no_grad()
    def scan(self, p: Tensor, first: Tensor, state: Tensor):
        """p [B, L, 81, C (+ Cg)] the record's input (`input`), first [B, L] episode starts, state [B, 81, dim] after the
        frame before frame 0 -> (the record through the previous frame, for every frame: the denoiser's input; the state
        after every frame: Mamba's input, the last one carried), both [B, L, 81, dim] fp32."""
        C, hp = self.channels, self.channels * len(self.a)
        assert p.shape[-1] == C + self.fovea, "the record's input is Record.input's"
        part = lambda z, h, c: torch.complex(z[..., :h], z[..., h:2 * h]).unflatten(-1, (c, -1))
        s = [part(state[..., :2 * hp], hp, C)] + ([part(state[..., 2 * hp:], self.fovea * len(self.a_f), self.fovea)] if self.fovea else [])
        ab = [(self.a, self.b, slice(0, C)), (self.a_f, self.b_f, slice(C, None))][:len(s)]
        feat = lambda zs: torch.cat([torch.cat([z.real.flatten(-2), z.imag.flatten(-2)], -1) for z in zs], -1)
        inp, st = [], []
        for i in range(p.shape[1]):
            s = [torch.where(first[:, i, None, None, None], torch.zeros_like(z), z) for z in s]
            inp.append(feat(s))
            x = p[:, i].float()
            s = [a * z + b * x[..., c, None] for z, (a, b, c) in zip(s, ab)]
            st.append(feat(s))
        return torch.stack(inp, 1), torch.stack(st, 1)


class GazeForecast(nn.Module):
    """The gaze forecast (P1.5, user 11-16; 20261115_gaze_learnability): the chooser's window distribution forecast
    from the chooser's own inputs and a linear map of the belief predicted before the frame (gaze.py's Gaze: fair.py's
    forecaster on the chooser head's trunk, a score per cell, a window's logit the sum of its nine cells' plus a bias)."""

    def __init__(self, cfg):
        super().__init__()
        from saccade import chooser as C                                 # chooser imports this module
        self.trunk, self.score = C.Head(cfg["fixation"]["chooser"]["history"]), nn.Linear(64, 1)
        self.bias = nn.Parameter(torch.zeros(49))
        self.belief = nn.Linear(cfg["belief"]["width"], 64)
        self.register_buffer("win", C.WIN.clone(), persistent=False)

    def forward(self, xx, b: Tensor) -> Tensor:
        ph, ctx, act = xx
        t = self.trunk
        x = t.local(ph.transpose(1, 2).flatten(2)) + (t.context(ctx) + t.action(act) + self.belief(b))[:, None] + t.position
        return self.score(t.blocks(x))[..., 0][:, self.win].sum(-1) + self.bias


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
        self.perception, self.belief, self.denoiser = Perception(cfg), Belief(cfg), Denoiser(cfg)
        self.pixels, self.tsp = PixelDecoder(cfg), TSP(cfg)
        self.change = ChangeMap(cfg) if cfg["heads"].get("change_map") else None   # P1-F5: removed (historical cfgs build it)
        self.outcome = Outcome(cfg)
        self.harmoniser = Harmoniser(cfg["losses"]["groups"], cfg["losses"]["harmoniser_init_sigma"],
                                     cfg["losses"].get("harmoniser_fixed_point_rate"))
        self.token_forecast = None
        if (cfg["heads"].get("forecast") or {}).get("tokens"):
            with torch.random.fork_rng(devices=[]):                      # its own draws: every other parameter and the
                torch.random.default_generator.manual_seed(cfg["heads"]["forecast"]["tokens"]["init_seed"])   # training RNG keep F5's
                self.token_forecast = TokenForecast(cfg)
        self.record = Record(cfg) if cfg.get("record") else None         # P1.5: spatial history (no parameters)
        self.gaze_forecast = None
        if gz := cfg["heads"].get("gaze_forecast"):                      # P1.5: its own draws, as token_forecast's
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(gz["init_seed"])
                self.gaze_forecast = GazeForecast(cfg)
        self.movement = None
        if mv := cfg["heads"].get("movement"):                           # its own draws, as token_forecast's
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(mv["init_seed"])
                self.movement = Movement(cfg, len(self.denoiser.phys) + G)

    def param_groups(self):
        """AdamW groups: encoder (perception) at encoder_lr_scale; weight decay only on Linear / Conv weights, as
        DIAMOND's configure_opt (biases, norms, embeddings, raw tables, Mamba's A / D / dt and the harmoniser excluded)."""
        o = self.cfg["optimizer"]
        decayed = {id(m.weight) for m in self.modules() if isinstance(m, (nn.Linear, nn.Conv1d, nn.Conv2d))}
        groups = {}
        for name, prm in self.named_parameters():
            if name.startswith("denoiser.place."):                       # the place memory: World-T3's own group
                continue
            enc = name.startswith("perception.")
            groups.setdefault((enc, id(prm) in decayed), []).append(prm)
        out = [{"params": v, "lr_scale": o["encoder_lr_scale"] if enc else 1.0,
                "weight_decay": o["weight_decay"] if decay else 0.0} for (enc, decay), v in groups.items()]
        if (place := self.denoiser.place) is not None:                   # (App. C.3, Table 3: its rate, decay on every
            m = self.cfg["memory"]                                       # memory parameter)
            out.append({"params": list(place.parameters()), "lr_scale": m["lr_scale"], "weight_decay": m["weight_decay"]})
        return out
