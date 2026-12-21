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


@dataclass(frozen=True)
class AssociationCarry:
    base: Tensor                                                         # B, keys, values: the sum over the readable rows
    pending: Tensor                                                      # B, lag, keys, values: the last frames' rows
    key: Tensor                                                          # B, keys: the last command's address

    def reset(self, first, fresh):
        """Before a frame starting a life (first [B]): every row is readable, and its percept completes no transition;
        before one starting a world (fresh [B]): nothing is left."""
        a, b = first[:, None, None], fresh[:, None, None]
        base = torch.where(b, 0., self.base + torch.where(a, self.pending.sum(1), 0.))
        return AssociationCarry(base, torch.where(a[..., None], 0., self.pending), torch.where(first[:, None], 0., self.key))


class Association(nn.Module):
    """Mamba's read of the experience store (AGENT.md decision 6; Codex, 20261221_phase5/store.py Association, without its
    age term: 20261221_memory_runtime/table.py): what followed earlier situations like this one. Row t is the transition
    t - 1 -> t: its key an address over the state after the command of t - 1, its value a distribution over the features
    of percept t; the read is the values' average under the match of the current percept's address (Katharopoulos et al.
    2020: a positive kernel, so the sum over any past is a keys x values table of constant size). Rows become readable
    once they leave the denoiser's window, or with their life."""

    def __init__(self, W, m):
        super().__init__()
        r = m["association"]
        self.layer, self.lag = r["layer"], m["window"] + 1
        self.norm = nn.LayerNorm(W)
        self.key, self.query = nn.Linear(W, r["keys"]), nn.Linear(W, r["keys"])
        self.query.load_state_dict(self.key.state_dict())
        self.value = nn.Sequential(nn.LayerNorm(W), nn.Linear(W, r["values"]))
        self.read = nn.Sequential(nn.Linear(W + r["values"], r["hidden"]), nn.SiLU(), nn.Linear(r["hidden"], W))
        nn.init.zeros_(self.read[-1].weight), nn.init.zeros_(self.read[-1].bias)

    def initial(self, batch, device):
        K, V = self.key.out_features, self.value[1].out_features
        return AssociationCarry(torch.zeros(batch, K, V, device=device), torch.zeros(batch, self.lag, K, V, device=device),
                                torch.zeros(batch, K, device=device))

    def scan(self, c, k, v, first=None, fresh=None):
        """Every frame's table [B, T, keys, values] from the chunk's addresses k and features v, and the carry after it;
        first / fresh [B, T]: the frames starting a life / a world (None: neither). Sums in fp64: tables are differences."""
        B, T = k.shape[:2]
        at, lag = torch.arange(B, device=k.device)[:, None], self.lag
        j = torch.arange(T, device=k.device).expand(B, T)
        rows = torch.cat([c.key[:, None], k[:, :-1]], 1)[..., None] * v[:, :, None]
        end = j + 1                                                      # the rows [pending, chunk) readable at frame j
        if first is not None:
            rows = rows.masked_fill(first[..., None, None], 0.)
            end = torch.maximum(end, torch.where(first, j + lag, 0).cummax(1).values)
        rows = torch.cat([c.pending, rows], 1)
        total = F.pad(rows.cumsum(1, dtype=torch.float64), (0, 0, 0, 0, 1, 0))
        if first is None:
            table = total[at, end].float() + c.base[:, None]
        else:
            start = torch.where(fresh, j + lag, 0).cummax(1).values      # the rows before the frame's own world
            table = (total[at, end] - total[at, start]).float() + c.base[:, None] * (start == 0)[..., None, None]
        left = torch.arange(T, T + lag, device=k.device) >= end[:, -1:]
        return table, AssociationCarry(table[:, -1].detach().clone(), (rows[:, -lag:] * left[..., None, None]).detach(),
                                       k[:, -1].detach().clone())

    def forward(self, x, c, first=None, fresh=None):
        """The residual stream x [B, 2 T, W] of (percept, action) pairs -> x with the read added to the percept tokens."""
        assert x.shape[1] % 2 == 0, "the association reads whole frames: a percept and its action"
        with torch.autocast(x.device.type, enabled=False):
            p, a = x[:, ::2].float(), x[:, 1::2].float()
            h = self.norm(p)
            table, c = self.scan(c, self.key(self.norm(a)).softmax(-1), self.value(p).softmax(-1), first, fresh)
            r = (table * self.query(h).softmax(-1)[..., None]).sum(2)
            r = r / r.sum(-1, keepdim=True).clamp_min(1e-10)             # square roots: Hellinger's geometry
            p = p + self.read(torch.cat([h, 16 * ((r + 1e-9).sqrt() - math.sqrt(1e-9))], -1))
            return torch.stack([p, a], 2).flatten(1, 2).to(x.dtype), c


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
        self.association = None
        if m := cfg.get("memory"):                                       # AGENT.md decision 6: its own draws; its read starts
            with torch.random.fork_rng(devices=[]):                      # at zero (the world without memory)
                torch.random.default_generator.manual_seed(m["association"]["init_seed"])
                self.association = Association(W, m)

    def initial(self, batch: int, device=None):
        carry = tuple(m.initial(batch, device) for m in self.mixers)
        return carry if self.association is None else (*carry, self.association.initial(batch, device or self.memory_out.weight.device))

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

    def forward(self, x: Tensor, carry, seq_idx: Tensor | None = None, backend: str | None = None, fresh: Tensor | None = None):
        """seq_idx [B, 2 T]: the tokens' life within the chunk (0: the carried one). With the memory, the carry's last
        entry is the association's; fresh [B, T]: the frames that start a new world (None: every life is one)."""
        out, first = [], None
        if seq_idx is not None and self.association is not None:
            life = seq_idx[:, ::2]
            first = life != F.pad(life[:, :-1], (1, 0))
            fresh = first if fresh is None else fresh
        for i, (norm, mixer, c) in enumerate(zip(self.norms, self.mixers, carry)):
            if self.association is not None and i == self.association.layer:
                x, table = self.association(x, carry[-1], first, fresh)
            y, c = mixer(norm(x), c, seq_idx, backend)
            x = x + y
            out.append(c)
        return self.final_norm(x), tuple(out if self.association is None else (*out, table))

    def memory(self, b: Tensor) -> Tensor:
        return self.memory_out(b).unflatten(-1, (self.K, -1))


def carry_rows(carry, rows):
    return tuple(type(c)(*(getattr(c, f.name)[rows] for f in fields(c))) for c in carry)


def carry_put(carry, rows, part):
    for c, p in zip(carry, part):                                        # MambaCarry, Mamba3Carry or AssociationCarry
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
        attention (PlaceMemory).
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
        (layer, x) -> x (PlaceRun, or a teacher pass's PlaceReads). pos [B, T, 2]: the frames' positions (spatial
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
        tokens'), in block order, for glimpse_step. place: the frame's place memory (PlaceStream). pos [B, 1, 2]: the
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

    def glimpse_step(self, g, code, prev_action, fix, cache: dict, kept, pos=None):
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


# ---- the place memory (AGENT.md decision 6, current form 12-22): one append-only store of the streams' own codes, a row
# per frame, and the denoiser's reader, which finds the sightings of each world cell by the learned location code and
# decides from their content, order and age what to use. Codex's line 12-18..12-22 (20261218_capability_reader,
# 20261221_phase5, 20261221_memory_runtime: the scored pass writes); the four T3 stores of AP1 world 1 run from commit
# b9046ff5. Mamba's reader of the same experience is Association, above. ----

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
    """The experience store of n streams, a row per frame, append-only: each world cell's key and one value per writing
    layer (fp16), the write's log quality, and the facts of the frame: position, life, world and, by its place in the
    row order, time. The streams share the cursor t; the first `blank` rows stand for the frames before a stream."""
    ROWS = {"key": 0, "quality": 0, "pos": 0, "world": -1, "life": -1}

    def __init__(self, mem, n, capacity, device, blank=0):
        loc = mem.location
        self.slots = loc.world.nonzero()[:, 0]
        S, half = len(self.slots), dict(device=device, dtype=torch.float16)
        assert S and bool((loc.slot >= 0).any()), "the location code is not calibrated (train.set_location)"
        self.offset, self.sim, self.window = loc.offset[self.slots], loc.sim[self.slots][:, self.slots].contiguous(), mem.window
        self.key = torch.zeros(n, capacity, S, mem.H * mem.hd, **half)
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
        return z

    def clone(self, capacity=None):
        """A copy of its own, with room for `capacity` rows."""
        z, t = copy.copy(self), self.t
        extra = (capacity or self.world.shape[1]) - t
        grow = lambda x, dim, fill: torch.cat([x.narrow(dim, 0, t), x.new_full((*x.shape[:dim], extra, *x.shape[dim + 1:]), fill)], dim)
        for k, fill in self.ROWS.items():
            setattr(z, k, grow(getattr(self, k), 1, fill))
        z.value = grow(self.value, 2, 0)
        return z

    def append(self, at: slice, key, pos, world, life):
        """The facts and keys of the frames at rows `at`; their values and quality follow, layer by layer, in the pass."""
        self.key[:, at], self.pos[:, at], self.world[:, at], self.life[:, at] = key.detach().to(self.key.dtype), pos, world, life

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
        for k in self.ROWS:
            getattr(self, k)[:, :self.t] = state[k].to(self.world.device)
        self.value[:, :, :self.t] = state["value"].to(self.world.device)

    @torch.no_grad()
    def candidates(self, lane, row, pos, world, life, stop):
        """Every sighting that the frames [F] (their stream, row and facts; world -1: no frame) may read, of the rows
        before `stop`: those of the same cell of the same world, of an earlier life or older than the denoiser's window.
        Returns Sightings' (src, where, spans)."""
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
        return src.int(), (lane * cap + row).int(), spans.int().contiguous()


class PlaceMemory(nn.Module):
    """What the denoiser writes and how it reads (AGENT.md decision 6). Written: at the first of each pair of layers, a
    value per world cell, the pass's own coarse token plus the glimpse's at its cell (the one-pass writer). Read: at the
    same layers, each world cell's token asks its sightings; score = (key + clock) . query + log quality, where the key
    is made of what was sensed, the clock of the sighting's log age and code match, and the quality is the signal the
    value was computed at. Two softmax heads with a learned empty answer, two stick-breaking heads from the newest
    sighting back (Tan et al. 2024). Both layers of the pair add the read through their own read-in and per-channel
    gate, started at zero."""

    def __init__(self, cfg):
        super().__init__()
        m, d, pc, sc = cfg["memory"], cfg["denoiser"], cfg["perception"], cfg["edm"]["shortcut"]
        r, W = m["reader"], d["width"]
        assert d["layers"] % m["stores"] == 0 and m["window"] == d["temporal_window"] and r["head_dim"] == m["value_channels"]
        self.c, self.H, self.hd, self.soft, self.window = m["value_channels"], r["heads"], r["head_dim"], r["softmax_heads"], m["window"]
        self.share, self.actions = d["layers"] // m["stores"], cfg["data"]["actions"]   # layers per read
        self.null = m["null_score"]
        self.context = math.log(sc["ramp"][0] * sc["context_signal"] / sc["k_max"] + sc["ramp"][1])   # life's quality
        self.location = Location(m["phases"])
        self.phi_v = nn.ModuleList([nn.Linear(W, self.c) for _ in range(m["stores"])])
        self.where = nn.Embedding(N, r["where_dim"])
        sensed = pc["periphery"]["token_dim"] + pc["lighting"]["dim"] + 2 + self.actions + 1 + 1 + r["where_dim"]
        self.key = nn.Sequential(nn.Linear(sensed, r["key_hidden"]), nn.SiLU(), nn.Linear(r["key_hidden"], self.H * self.hd))
        self.clock = nn.Sequential(nn.Linear(2, r["clock_hidden"]), nn.SiLU(), nn.Linear(r["clock_hidden"], self.H * self.hd))
        self.query = nn.Sequential(nn.LayerNorm(W), nn.Linear(W, self.H * self.hd))
        self.miss = nn.Linear(self.H * self.hd, self.H)
        self.output = nn.Parameter(torch.eye(self.c).repeat(m["stores"], self.H, 1, 1) / self.H)   # the heads' mean
        self.read_in = nn.ModuleList([nn.Linear(self.c, W, bias=False) for _ in range(d["layers"])])
        self.gate = nn.ParameterList([nn.Parameter(torch.zeros(W)) for _ in range(d["layers"])])
        # The clock is evaluated at a few points and interpolated over every age in the kernel: Chebyshev nodes in log
        # age at the centre match, and the match's slope at fewer nodes (Codex, 20261221_memory_runtime/fast.py).
        ages, slopes, limit = r["clock_nodes"], r["clock_slope_nodes"], r["clock_limit"]
        top, x = math.log(limit), torch.arange(limit + 1, dtype=torch.float64).clamp(min=1).log()
        node = lambda n: torch.cos((torch.arange(n, dtype=torch.float64) + 0.5) * math.pi / n)
        poly = lambda y, n: torch.cos(torch.arange(n) * y.clamp(-1, 1).acos()[:, None])       # T_0 .. T_(n - 1)
        fit = lambda n: poly(2 * x / top - 1, n) @ torch.linalg.inv(poly(node(n), n))
        lo, self.centre, hi = r["clock_match"]
        self.ages, age = ages, lambda n: (node(n) + 1) * top / 2
        points = torch.stack([torch.cat([age(ages), age(slopes), age(slopes)]),
                              torch.tensor([self.centre] * ages + [hi] * slopes + [lo] * slopes, dtype=torch.float64)], 1)
        self.span = hi - lo
        self.register_buffer("clock_points", points.float(), persistent=False)
        self.register_buffer("clock_basis", torch.cat([fit(ages), fit(slopes)], 1).float().contiguous(), persistent=False)

    def match(self, sim):
        """A code match as the clock reads it (Codex, 20261218_phase2): the calibrated pairs lie in 0.94 .. 1.0."""
        return 5 * (sim - 0.8)

    def clock_nodes(self):
        """The clock's coefficients on clock_basis [modes, H, hd]."""
        y, a = self.clock(self.clock_points), self.ages
        s = (len(y) - a) // 2
        return torch.cat([y[:a], (y[a:a + s] - y[a + s:]) / self.span]).view(-1, self.H, self.hd)

    @torch.no_grad()
    def clock_error(self):
        """The interpolated clock's largest departure from the clock itself over every age and calibrated match, relative
        to the clock's root mean square: the interpolation holds only while the learned clock stays smooth."""
        slots = self.location.world
        sim = self.match(self.location.sim[slots][:, slots].unique())
        sim = sim[torch.linspace(0, len(sim) - 1, 16, device=sim.device).long()]
        age = torch.arange(1, len(self.clock_basis), device=sim.device)
        with torch.autocast(sim.device.type, enabled=False):
            exact = self.clock(torch.stack(torch.broadcast_tensors(age.float().log()[:, None], sim), -1))
            b = self.clock_basis[1:, None].expand(-1, len(sim), -1).clone()
            b[..., self.ages:] *= (sim - self.centre)[:, None]
            near = b @ self.clock_nodes().flatten(1)
        return float((near - exact).abs().max() / exact.square().mean().sqrt())

    def store(self, n, capacity, device, blank=0):
        return PlaceStore(self, n, capacity, device, blank)

    def sight(self, P: Percept, motion, prev_action, slots):
        """Each world cell's key [B, T, S, H hd] from what was sensed: its coarse token, whether the glimpse covered it,
        the lighting, the sensed step into the frame, the command before it (-1: none) and which cell it is. Detached
        percepts: the encoder learns nothing from the memory (losses.stop_gradient)."""
        look = P.p.new_zeros(*P.p.shape[:2], N).scatter(-1, window(P.fix), 1.)[:, :, slots]
        frame = torch.cat([P.v.detach().float(), motion.float(), F.one_hot(prev_action + 1, self.actions + 1).float()], -1)
        p = P.p.detach()[:, :, slots].float()
        return self.key(torch.cat([p, frame[:, :, None].expand(-1, -1, len(slots), -1), look[..., None].float(),
                                   self.where(slots).expand(*p.shape[:3], -1)], -1))

    def value(self, s, h, fix, slots):
        """Hidden states [B, T, >= N + G, W] -> each world cell's value [B, T, S, c]: phi_V of its token, each glimpse
        token's added at its cell."""
        v = self.phi_v[s](h[:, :, :N + G])
        v = v[:, :, :N].scatter_add(2, window(fix)[..., None].expand(-1, -1, -1, self.c), v[:, :, N:])
        return v[:, :, slots]

    def read(self, s, x, store: PlaceStore, index, *fresh):
        """The frames x [B, T, n, W] at read s: every world cell's read [B, T, S, c] of its candidates `index`; fresh: the
        chunk's own keys and values, attached."""
        q = self.query(x[:, :, store.slots].float().flatten(0, 2))
        empty = self.miss(q).contiguous()
        with torch.autocast(x.device.type, enabled=False):
            q = q.view(-1, self.H, self.hd).contiguous()
            z = torch.einsum("nhd,khd->nhk", q.float(), self.clock_nodes()).contiguous()
            y = FU.Sightings.apply(q, z, empty, store.key.flatten(0, 2), store.value[s].flatten(0, 2), *index,
                                   self.match(store.sim), store.quality.flatten(), self.clock_basis, self.centre, self.ages,
                                   self.soft, x.shape[1], *fresh)
        return torch.einsum("qhj,hkj->qk", y, self.output[s]).view(*x.shape[:2], len(store.slots), self.c)

    def inject(self, i, x, r):
        """x <- x + gamma (.) W_out r at layer i, on the world cells' coarse tokens."""
        r, slot = self.read_in[i](r), self.location.slot
        if FU.bf16_autocast(x) and x.dtype == torch.float32 and x.is_contiguous() and r.dtype == torch.bfloat16:
            return FU.Inject.apply(x, r.contiguous(), self.gate[i], slot)
        add = (r * self.gate[i])[:, :, slot.clamp(min=0).long()] * (slot >= 0)[:, None]
        return torch.cat([x[:, :, :N] + add.to(x.dtype), x[:, :, N:]], 2)

    def run(self, store: PlaceStore, P: Percept, c: dict, prefix):
        """A chunk c of the store's streams (data.gather's fields [B, L]; the first `prefix` frames context only, already
        stored) whose new frames' percepts are P: their facts and keys are appended here, their values by the pass that
        reads (PlaceRun). The caller advances store.t once every stream's rows are written."""
        t, new = store.t, c["valid"].shape[1] - prefix
        world, life, pos = c["world"].masked_fill(~c["valid"], -1), c["episode"], c["position"]
        motion = (pos[:, prefix:] - pos[:, prefix - 1:-1]) * ~c["first"][:, prefix:, None]
        key = self.sight(P, motion, c["prev_action"][:, prefix:], store.slots).to(store.key.dtype)
        store.append(slice(t, t + new), key, pos[:, prefix:], world[:, prefix:], life[:, prefix:])
        row = torch.arange(t - prefix, t + new, device=pos.device).expand_as(world)
        lane = torch.arange(len(world), device=pos.device)[:, None].expand_as(world)
        return PlaceRun(self, store, lane, row, pos, world, life, t + new, c["fixation"], key)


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
        new, st = self.key.shape[1], self.store
        at, v = slice(st.t, st.t + new), self.mem.value(s, x[:, -new:], self.fix[:, -new:], st.slots).to(st.value.dtype)
        st.value[s][:, at] = v.detach()
        if s == 0:
            st.quality[:, at] = self.mem.context if self.scale is None else self.scale[:, -new:].log()
        return (self.key, v) if torch.is_grad_enabled() else ()


class PlaceStream(PlaceReads):
    """Live or dreamed streams, one frame at a time: read() places the frame, every denoiser pass then makes its own reads
    from its hidden states, and the context pass (context_pass) commits the frame's row. fork(): the same past, copied on
    its first write (a dream never changes the real entries). pick(): the same frame of chosen streams, read only."""

    def __init__(self, mem, n, device, capacity=256):
        super().__init__(mem, {})
        self.rows, self.owned, self.whole, self.capture = mem.store(n, capacity, device), True, True, None
        self.lane = torch.arange(n, device=device)

    def fork(self):
        z = copy.copy(self)
        z.rows, z.owned, z.reads = copy.copy(self.rows), False, {}
        return z

    def read(self, pos, life, world=None):
        """The frame's position [n, 1, 2], life and world [n, 1] (None: each life its own world)."""
        world, st = life if world is None else world, self.rows
        self.frame, self.reads = (pos, life, world), {}
        self.index = st.candidates(self.lane, torch.full_like(self.lane, st.t), pos[:, 0], world[:, 0], life[:, 0], st.t)

    def pick(self, ix):
        z = self.fork()
        src, where, spans = self.index
        z.lane, z.frame, z.whole = self.lane[ix], tuple(f[ix] for f in self.frame), False
        z.index = src, where[ix].contiguous(), spans.view(len(where), -1, 2)[ix].flatten(0, 1).contiguous()
        return z

    def __call__(self, i, x):
        if i % self.mem.share == 0:
            if self.capture is not None:
                self.capture.append(x[:, :, :N + G])
            self.reads[i // self.mem.share] = self.mem.read(i // self.mem.share, x, self.rows, self.index)
        return super().__call__(i, x)

    @torch.no_grad()
    def commit(self, P: Percept, prev_action):
        """This frame's row, its values from the context pass's hidden states."""
        assert self.whole, "picked streams only read"
        t, mem, (pos, life, world) = self.rows.t, self.mem, self.frame
        if not self.owned or t == self.rows.world.shape[1]:
            self.rows, self.owned = self.rows.clone(t + 256), True
        st, at = self.rows, slice(t, t + 1)
        motion = (pos - st.pos[:, t - 1:t]) * (st.life[:, t - 1:t] == life)[..., None] if t else torch.zeros_like(pos)
        st.append(at, mem.sight(P, motion, prev_action, st.slots), pos, world, life)
        for s, h in enumerate(self.capture):
            st.value[s][:, at] = mem.value(s, h, P.fix, st.slots).to(st.value.dtype)
        st.quality[:, at], st.t, self.capture = mem.context, t + 1, None


@torch.no_grad()
def place_context(den: "Denoiser", x, prev_action, memory, fix, episode, valid, run: PlaceRun, cfg, gen=None, pos=None):
    """A chunk in its context role through the place memory (as in life and dreams): one fresh draw to the context signal
    level, labelled at the finest step, writes the chunk's values. Returns run."""
    k, tc = den.k_max, cfg["edm"]["shortcut"]["context_signal"]
    zc = tuple(z.to(a.dtype) for z, a in zip(context_noise(tuple(a.float() for a in x), tc / k, gen), x))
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
    PlaceRun, written by this pass with each frame's physical ramp weight as the quality of what it stores (the one-pass
    writer); the bootstrap teacher passes add the same reads, detached. pos: the frames' positions (spatial RoPE).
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
    returned beside the frame. place: the frame's place memory (PlaceStream, after its read()). pos [B, 1, 2]: the
    frame's position (spatial RoPE): awake the sensed one, in a dream the sampled one."""
    ladder, e, d = shortcut_ladder(cfg)
    m0 = memory[0] if isinstance(memory, tuple) else memory             # P1.5: (memory tokens, spatial history)
    k, dev, B = den.k_max, m0.device, m0.shape[0]
    clamp = cfg["perception"]["periphery"]["tanh_clamp"]
    randn = lambda shp: torch.randn(shp, device=dev, generator=gen)
    code = lambda s_, e_: torch.full((B, 1), shortcut_code(s_, e_, k), device=dev)
    move = lambda z, x, tau: z + (x.float().clamp(-clamp, clamp) - z) / (1 - tau) * d
    p, v = randn((B, 1, *shapes[0])), randn((B, 1, *shapes[2]))
    g0 = torch.zeros((B, 1, *shapes[1]), device=dev)                   # never read by the physical tokens
    for s_, tau in ladder:
        out, _ = den.step((p, g0, v), code(s_, e), prev_action, memory, fix, cache, place=place, pos=pos)
        p, v = move(p, out[0], tau), move(v, out[2], tau)
    chosen = choose(p, v) if choose is not None else None
    fix = fix if chosen is None else chosen
    tc = cfg["edm"]["shortcut"]["context_signal"]
    pc, vc = ((1 - tc / k) * randn(t.shape) + tc / k * t for t in (p, v))
    g, kept = randn((B, 1, *shapes[1])), []
    for i, (s_, tau) in enumerate(ladder):
        if i == 0:                                                       # one full pass keeps the physical keys / values
            xg = den.step((pc, g, vc), (code(tc, k.bit_length() - 1), code(s_, e)), prev_action, memory, fix, cache, kept,
                          place=place, pos=pos)[0][1]
        else:                                                            # then the 9 glimpse tokens alone
            xg = den.glimpse_step(g, code(s_, e), prev_action, fix, cache, kept, pos=pos)
        g = move(g, xg, tau)
    return (p, g, v) if chosen is None else ((p, g, v), fix)


def context_noise(parts, tau, gen=None):
    """Dreamer 4's slightly corrupted past input: one fresh draw at signal level tau per part."""
    return tuple((1 - tau) * torch.randn(x.shape, device=x.device, generator=gen) + tau * x for x in parts)


def context_pass(den: Denoiser, x, prev_action, memory, fix, cache, cfg, gen=None, place=None, prepared=None, pos=None):
    """Enter a finished frame into the context once (STEP_SPEC 7): Dreamer 4's past inputs "slightly corrupted", one
    fresh draw to the context signal level, labelled at the finest step; one pass in its context role writes its keys
    / values. Returns the new cache. place (PlaceStream): the pass also writes the frame's row of the store.
    prepared: that draw, made by a caller that needs it too (an arm's denoiser record reads the same sample). pos: the
    frame's position (spatial RoPE)."""
    k = den.k_max
    tau = cfg["edm"]["shortcut"]["context_signal"] / k
    xs = context_noise(x, tau, gen) if prepared is None else prepared
    code = torch.full((x[0].shape[0], 1), shortcut_code(cfg["edm"]["shortcut"]["context_signal"], k.bit_length() - 1, k),
                      device=x[0].device)
    if place is not None:
        place.capture = []
    _, new = den.step(xs, code, prev_action, memory, fix, cache, place=place, pos=pos)
    if place is not None:
        place.commit(Percept(*x, fix), prev_action)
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
        if FU.ENABLED and p.is_cuda and not self.fovea:
            return FU.record(p, first, state, self.a, self.b)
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
        if (mv := cfg["heads"].get("movement")) and cfg.get("memory"):   # its own draws, as token_forecast's; its target
            with torch.random.fork_rng(devices=[]):                      # is the memory's motion sensor
                torch.random.default_generator.manual_seed(mv["init_seed"])
                self.movement = Movement(cfg, len(self.denoiser.phys) + G)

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
