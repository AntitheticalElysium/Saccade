"""Skip blocks of unrequested writes in the spatial gradient.
The derivative is the staged asking._sources on the same 8 destinations in the
same order. There are no atomics or truncations. Empty groups have a zero contribution.
"""

import triton
import triton.language as tl


@triton.jit
def _sources(
    Y,
    C,
    GO,
    Edge,
    Dest,
    DT,
    DM,
    DV,
    NEW: tl.constexpr,
    NS: tl.constexpr,
    H: tl.constexpr,
    T: tl.constexpr,
    NT: tl.constexpr,
    M: tl.constexpr,
    NM: tl.constexpr,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """What a sighting of the chunk's own is owed by the frames that asked it: the gradient of its key and of its contents."""
    i = tl.program_id(0)
    h, a, u, w, r, t, m = (
        tl.arange(0, H),
        tl.arange(0, D),
        tl.arange(0, NT),
        tl.arange(0, NM),
        tl.arange(0, BLOCK),
        tl.arange(0, T),
        tl.arange(0, M),
    )
    dt, dm, dv = (
        tl.full((T,), 0.0, tl.float32),
        tl.full((M,), 0.0, tl.float32),
        tl.full((D,), 0.0, tl.float32),
    )
    for start in range((i // NS) % NEW + 1, NEW, BLOCK):  # a row comes before every frame that asks it
        e = i * NEW + start + r
        d = tl.load(Dest + e, start + r < NEW, other=-1)
        if tl.max(d, 0) >= 0:
            ok = d >= 0
            dz, q = (
                tl.load(Edge + e[:, None] * 2 * H + h[None, :], ok[:, None], other=0.0),
                tl.load(Edge + e[:, None] * 2 * H + H + h[None, :], ok[:, None], other=0.0),
            )
            ask = d[:, None, None] * H + h[None, :, None]
            ct = tl.load(C + ask * (NT + NM) + u[None, None, :], ok[:, None, None], other=0.0).to(tl.float32)
            cm = tl.load(C + ask * (NT + NM) + NT + w[None, None, :], ok[:, None, None], other=0.0).to(
                tl.float32
            )
            yt = tl.load(Y + d[:, None] * (T + M) + t[None, :], ok[:, None], other=0.0).to(tl.float32)
            ym = tl.load(Y + d[:, None] * (T + M) + T + m[None, :], ok[:, None], other=0.0).to(tl.float32)
            dlt, dlm = tl.sum(dz[:, :, None] * ct, 1), tl.sum(dz[:, :, None] * cm, 1)
            dt += tl.reshape(tl.sum(dlt[:, :, None] * tl.reshape(yt, (BLOCK, NT, T // NT)), 0), (T,))
            dm += tl.reshape(tl.sum(dlm[:, :, None] * tl.reshape(ym, (BLOCK, NM, M // NM)), 0), (M,))
            dv += tl.sum(
                tl.sum(
                    q[:, :, None] * tl.load(GO + ask * D + a[None, None, :], ok[:, None, None], other=0.0), 1
                ),
                0,
            )
    tl.store(DT + i * T + t, dt)
    tl.store(DM + i * M + m, dm)
    tl.store(DV + i * D + a, dv)


class Empty:
    def __getitem__(self, grid):
        def launch(*args, **kw):
            return _sources[grid](*args[:-1], 8, **dict(kw, num_warps=1, num_stages=2))

        return launch
