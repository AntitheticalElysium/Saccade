"""Optional optimized operations for the isolated live benchmark."""

from live import *
from saccade import gaze_rollout as GR, fused as FU
import inspect


@triton.jit
def _scan(X, A, C, Mask, State, In, Out, T: tl.constexpr, BL: tl.constexpr):
    # contiguous flattened oscillator coordinate of (cell,channel,mode)
    b = tl.program_id(0)
    i = tl.program_id(1) * BL + tl.arange(0, BL)
    cell = i // 512
    j = cell * 1024 + i % 512
    a = tl.load(A + i % 32 * 2)
    u = tl.load(A + i % 32 * 2 + 1)
    v = tl.load(C + i % 32 * 2)
    w = tl.load(C + i % 32 * 2 + 1)
    r = tl.load(State + b * 81 * 1024 + j)
    q = tl.load(State + b * 81 * 1024 + j + 512)
    for t in range(T):
        step = b * T + t
        reset = tl.load(Mask + step)
        r = tl.where(reset, 0.0, r)
        q = tl.where(reset, 0.0, q)
        x = tl.load(X + step * 81 * 16 + i // 32).to(tl.float32)
        pos = step * 81 * 1024 + j
        tl.store(In + pos, r)
        tl.store(In + pos + 512, q)
        old = r
        r = (a * r - u * q) + v * x
        q = (a * q + u * old) + w * x
        tl.store(Out + pos, r)
        tl.store(Out + pos + 512, q)


@torch.no_grad()
def scan(self, p, first, state):
    assert p.shape[-2:] == (81, 16) and not self.fovea
    b, t = p.shape[:2]
    x = torch.empty((b, t, 81, 1024), device=dev)
    y = torch.empty_like(x)
    _scan[(b, 81 * 4)](
        p.contiguous(),
        torch.view_as_real(self.a),
        torch.view_as_real(self.b),
        first.contiguous(),
        state.contiguous(),
        x,
        y,
        t,
        128,
        enable_fp_fusion=False,
    )
    return x, y


@triton.jit
def _rms(X, Mod, Bias, Y, Stride, Rows: tl.constexpr, N: tl.constexpr, BL: tl.constexpr):
    n = tl.program_id(0) * BL + tl.arange(0, BL)
    pos = tl.arange(0, 256)
    idx = n[:, None] * 256 + pos[None, :]
    x = tl.load(X + idx, n[:, None] < N, 0.0).to(tl.float32)
    y = x * tl.rsqrt(tl.sum(x * x, 1)[:, None] / 256 + 1.1920928955078125e-7)
    off = (n // Rows)[:, None] * Stride + pos[None, :]
    m = tl.load(Mod + off, n[:, None] < N, 0.0).to(tl.float32)
    b = tl.load(Bias + off, n[:, None] < N, 0.0).to(tl.float32)
    tl.store(Y + idx, y * (1 + m).to(tl.bfloat16).to(tl.float32) + b, n[:, None] < N)


def rms(x, m, bias):
    assert x.is_contiguous() and x.size(-1) == 256
    y = torch.empty_like(x, dtype=torch.bfloat16)
    rows = x.numel() // 256
    _rms[(triton.cdiv(rows, 8),)](x, m, bias, y, m.stride(0), x.size(-2), rows, 8, enable_fp_fusion=False)
    return y


def current_tokens(den, base, belief, rotary, spatial=None):
    coarse, light, *mods = base
    x = torch.cat((coarse, light, belief + den.kind[3]), -2)
    pair = [
        tuple(z.reshape(-1, z.size(-2), 32).expand(len(x), -1, -1).contiguous() for z in group)
        for group in (rotary, spatial)
    ]
    for blk, mod in zip(den.blocks, mods):
        shift, scale, gate, shift2, scale2, gate2 = mod.chunk(6, -1)
        h = rms(x, scale, shift)
        att = blk.attn
        raw = att.qkv(h).unflatten(-1, (3, att.H, att.hd))
        q = torch.empty_like(raw.select(-3, 0), memory_format=torch.contiguous_format)
        k = torch.empty_like(q)
        cos, sin = pair[int(blk.temporal)]
        n = q.numel() // 64
        FU._norm_rotary[(triton.cdiv(n, 32), 2)](
            raw, att.qn.weight, att.kn.weight, cos, sin, q, k, n, 4, 64, 32, enable_fp_fusion=False
        )
        reply = att.attend(*(v.transpose(-3, -2) for v in (q, k, raw.select(-3, 2))))
        x = FU.eye_modulate(x, gate, reply, True)
        hidden = FU.SwiGLU.apply(blk.gate_up(rms(x, scale2, shift2)))
        x = FU.eye_modulate(x, gate2, blk.down(hidden), True)
    return den.final_norm(x)[:, 0, : M.N]


def spill():
    # Pinned write-behind to retain the entire sensory and state history. The two active readers
    # address their own projections; older raw entries never have to be copied to concatenate.
    store_fields = {"sensory", "visual_key", "quality"}

    def append(self, fields):
        s = fields["life"].size(1)
        assert all(x.shape[:2] == (len(self.ids), s) for x in fields.values())
        if not hasattr(self, "archive"):
            self.archive = []
        self.archive.append(
            {k: x.detach().to("cpu", non_blocking=True) for k, x in fields.items() if k not in store_fields}
        )
        for k in store_fields & fields.keys():
            x = fields[k]
            self.rows[k] = torch.cat([self.rows[k], x], 1) if k in self.rows else x
        self.t += s

    History.append = append


def selective(period):
    native = M.checkpoint

    def call(func, *a, **kw):
        d = getattr(func, "__defaults__", None)
        if d is None or not isinstance(d[0], M.Block):
            return native(func, *a, **kw)
        if (
            not torch.is_grad_enabled()
            or period == "off"
            or (period == "spatial" and d[0].temporal)
            or (period == "temporal" and not d[0].temporal)
        ):
            return func(*a)
        kw["preserve_rng_state"] = False
        return native(func, *a, **kw)

    M.checkpoint = call


def install(flags):
    options = set(flags.split("+"))
    if "compact" in options:
        import compact

        compact.install()
    if "trim" in options:
        import short_writer

        short_writer.install()
    if "poly" in options:
        Vision.interpolate = True
    if "nofill" in options:
        torch.utils.deterministic.fill_uninitialized_memory = False
    if "norm" in options:
        import layers

        layers.norm()
    if "inject" in options:
        import layers

        layers.change()
    if "pack" in options:
        import memory_pages

        memory_pages.install()
    elif "spill" in options:
        spill()
    if "scan" in options:
        M.Record.scan = scan
    if "eye" in options:
        GR.current_tokens = current_tokens
    if "mirror" in options:
        import_module("artifacts.experiments.20261208_ap1_speed_eye.fast").install()
    if "sac" in options:
        import_module("artifacts.experiments.20261208_ap1_speed_place.selective").install()
    if "fastatom" in options:
        torch.use_deterministic_algorithms(False)
    for v in ["off", "spatial", "temporal", "all"]:
        if v in options:
            selective(v)
