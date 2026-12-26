"""Same grouped operation as maze_cpu.reduce, reusable without model import side effects."""
import torch
import torch.nn.functional as F

def reduce(y, count, fresh, none, lie, key, kin, val, src, where, spans, pair, quality, nt, length, *new):
    assert not new and key.device.type == "cpu"
    Q, H, P = count.shape
    S = Q // len(where)
    n = pair.shape[-1]
    W = lie.shape[-1]
    out = val.new_zeros(Q, H, val.shape[-1], dtype=torch.float32)
    ret = out.new_zeros(Q, H, W)
    if not src.numel():
        return out, ret
    asking = torch.arange(Q).repeat_interleave(spans[:, 1])
    values = src.long()
    stamp = values // S
    t = where[asking // S]
    diff = (t - stamp).float().clamp(min=1).log()
    lo = torch.full((Q,), torch.inf).scatter_reduce(0, asking, diff, "amin")
    begin = key.shape[-1]
    size = kin.shape[-1] // (P - nt)
    assert begin + kin.shape[1] == y.shape[-1]
    peak = none.clone().float()
    w = torch.empty(len(src), H)
    for a in range(0, len(src), 24576):
        s = slice(a, a + 24576)
        i = asking[s]
        kt = (y[i, :begin] * key[values[s]].float()).view(len(i), nt, -1).sum(-1)
        km = (y[i, begin:] * kin[stamp[s]].float()).view(len(i), P - nt, size).sum(-1)
        matches = torch.cat((kt, km), 1)
        way = pair[values[s] % S, i % S] if pair.ndim == 3 else pair[s]
        loc = (way[:, None] * lie[i, :, :n]).sum(-1)
        z = (
            (matches[:, None] * count[i]).sum(-1)
            + loc
            - (diff[s] - lo[i])[:, None] * fresh[i]
            + quality[stamp[s], None]
        )
        peak.scatter_reduce_(0, i[:, None].expand_as(z), z, "amax")
        w[s] = z
    w = (w - peak[asking]).exp()
    norm = (none.float() - peak).exp().index_add_(0, asking, w)
    w /= norm[asking]
    for a in range(0, len(src), 24576):
        s = slice(a, a + 24576)
        i = asking[s]
        v = val[values[s]].float()
        way = pair[values[s] % S, i % S] if pair.ndim == 3 else pair[s]
        k = F.pad(torch.cat([way, torch.ones(len(i), 1), diff[s, None]], 1), (0, W - n - 2))
        out.index_add_(0, i, w[s, :, None] * v[:, None])
        ret.index_add_(0, i, w[s, :, None] * k[:, None])
    return out, ret

