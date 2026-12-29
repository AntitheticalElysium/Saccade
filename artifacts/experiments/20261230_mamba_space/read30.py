"""Use the same spatial lookup when also learning the original scene and the memory writer."""

from base30 import M, torch, HERE, GPU
import spatial29 as reference
import fast29
from generate30 import generated
from pixel30 import _recall

assert generated() == (HERE / "pixel30.py").read_text()


class Dispatch(fast29.Dispatch):
    def __init__(self, shift, variance=None, border=0.0, confidence=None):
        assert not border
        super().__init__(shift, variance, border, confidence)


class Trainable(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        y,
        count,
        fresh,
        none,
        lie,
        key,
        kin,
        val,
        src,
        where,
        spans,
        pair,
        quality,
        win,
        trust,
        nt,
        length,
        *new,
    ):
        tensor = tuple(
            t.contiguous()
            for t in (
                y,
                count,
                fresh,
                none,
                lie,
                key,
                kin,
                val,
                src,
                where,
                spans,
                pair,
                quality,
                win,
                trust,
            )
        )
        (q, h, p), t, width = count.shape, key.shape[-1], lie.shape[-1]
        assert len(new) == 3 and pair.shape == (src.numel(), 10)
        a, b, c = new
        batch, n, ns, _ = a.shape
        assert q == batch * length * ns and where.shape == (batch * length,) and n <= length
        assert b.shape[:2] == a.shape[:2] and a.shape[:3] == c.shape[:3]
        ctx.shapes = tuple((z.dtype, z.shape) for z in new)
        out = y.new_empty((q, h, val.shape[1]), dtype=torch.float32)
        seen = y.new_empty((q, h, width), dtype=torch.float32)
        stats = y.new_empty((q, h), dtype=torch.float32)
        ctx.spec = dict(
            TLEN=length,
            NEW=n,
            NS=ns,
            H=h,
            T=t,
            NT=nt,
            M=kin.shape[1],
            NM=p - nt,
            D=val.shape[1],
            PAIR=pair.shape[-1],
            WIDE=width,
            TABLE=False,
            BLOCK=16,
            num_warps=4,
            enable_fp_fusion=False,
        )
        _recall[(q,)](*tensor, out, seen, stats, *([None] * 12), BACK=False, **ctx.spec)
        ctx.save_for_backward(*tensor, out, seen, stats)
        return out, seen

    @staticmethod
    def backward(ctx, go, gs):
        a = ctx.spec
        raw = ctx.saved_tensors
        inds = (0, 1, 2, 3, 4, 11, 13, 14)
        grads = {i: torch.empty_like(raw[i], dtype=torch.float32) for i in inds}
        cells = len(raw[0]) // a["TLEN"] * a["NEW"]
        new = a["NEW"]
        dev = raw[0].device
        edge = torch.empty((cells, new, 2 * a["H"]), device=dev)
        dest = torch.full((cells, new), -1, dtype=torch.int32, device=dev)
        go = go.contiguous()
        _recall[(len(raw[0]),)](*raw, go, gs.contiguous(), *grads.values(), edge, dest, BACK=True, **a)
        dt, dm, dv = (torch.empty((cells, a[key]), device=dev) for key in ("T", "M", "D"))
        M.AS._sources[(cells,)](
            raw[0],
            raw[1],
            go,
            edge,
            dest,
            dt,
            dm,
            dv,
            *(a[k] for k in ("NEW", "NS", "H", "T", "NT", "M", "NM", "D")),
            16,
            num_warps=4,
            enable_fp_fusion=False,
        )
        fresh = (dt, dm.reshape(-1, new, a["NS"], a["M"]).sum(2), dv)
        live = tuple(z.view(shape).to(dtype) for z, (dtype, shape) in zip(fresh, ctx.shapes))
        return tuple(grads[i].to(raw[i].dtype) if i in inds else None for i in range(17)) + live


def read(y, count, fresh, none, lie, key, kin, val, src, where, spans, pack, quality, nt, length, *new):
    if not new:
        return fast29.read(
            y, count, fresh, none, lie, key, kin, val, src, where, spans, pack, quality, nt, length
        )
    return Trainable.apply(
        y,
        count,
        fresh,
        none,
        lie,
        key,
        kin,
        val,
        src,
        where,
        spans,
        pack[0],
        quality,
        pack[1],
        pack[2],
        nt,
        length,
        *new,
    )
