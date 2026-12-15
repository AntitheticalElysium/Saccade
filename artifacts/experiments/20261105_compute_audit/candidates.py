"""Isolated implementation prototypes. Nothing imports these in production."""
import torch
import torch.nn.functional as F
from saccade import model as M

ORIGINAL_ATTEND = M.Attention.attend
ORIGINAL_DENOISED = M.denoised


def grouped_attention(self, q, k, v, mask=None):
    """Temporal locations are independent heads: [B,locations,H,T,D] -> [B,locations*H,T,D].

    Keep 4-D SDPA, but broadcast the [B,1,T,T] episode mask without copying it
    `locations` times. Spatial and streaming calls retain their original path.
    """
    if mask is None or len(q.shape[:-3]) != 2:
        return ORIGINAL_ATTEND(self, q, k, v, mask)
    B, locations, H, T, D = q.shape
    assert mask.shape == (B, 1, 1, T, k.shape[-2])
    take = lambda a: a.reshape(B, locations*H, a.shape[-2], D)
    out = F.scaled_dot_product_attention(take(q), take(k), take(v), attn_mask=mask[:, 0])
    out = out.reshape(B, locations, H, T, D)
    return self.out(out.transpose(-3, -2).flatten(-2))


def pixel_pair(decoder, ft, fr, v, cells):
    """Exactly the two current mean branches, sharing their identical scale calculation."""
    vv = v.unsqueeze(-2).expand(*cells.shape, v.shape[-1])
    scale = decoder.scale(torch.cat([vv, decoder.cell(cells)], -1))
    return (decoder.mean(ft), scale), (decoder.mean(fr), scale)


def physical_step(den, p, v, c_noise, action, memory, cache):
    """The physical queries of factorised step(), with unused current glimpse rows pruned.

    Historical glimpse KV stays in the caller's cache for the later glimpse stage.
    The physical stage's own uncommitted KV is discarded by the current sampler.
    """
    assert den.factorised
    tok = torch.cat([den.inp[0](p)+den.pos+den.kind[0],
                     (den.inp[2](v)+den.kind[2]).unsqueeze(-2), memory+den.kind[3]], -2)
    idx = torch.arange(M.N, device=p.device).expand(*p.shape[:-2], M.N)
    ang = torch.cat([(idx % M.GRID)[..., None]*den.f_space,
                     (idx // M.GRID)[..., None]*den.f_space], -1)
    ang = torch.cat([ang, ang.new_zeros(*ang.shape[:-2], 1+den.K, ang.shape[-1])], -2)
    c = den.cond(c_noise, action)
    at = torch.full((len(p),1,1), float(cache['t']), device=p.device)*den.f_time
    i = 0
    for block in den.blocks:
        if block.temporal:
            kv = tuple(None if a is None else a.index_select(1,den.phys) for a in cache['kv'][i])
            tok = block(tok,c,at,None,kv)[0]; i += 1
        else:tok = block(tok,c,ang)[0]
    shift,scale = den.final_mod(F.silu(c)).unsqueeze(2).chunk(2,-1)
    h = den.final_norm(tok)*(1+scale)+shift
    return den.out[0](h[:,:,:M.N]), den.out[2](h[:,:,M.N])


def pruned_denoised(den,x,sigma,action,memory,fix,cache,bound,sd=1.,keep=None):
    # In _cascade only the physical pass uses a single level and no keep list.
    if not den.factorised or isinstance(sigma,tuple) or keep is not None:
        return ORIGINAL_DENOISED(den,x,sigma,action,memory,fix,cache,bound,sd,keep)
    cs,co,ci,cn = M.precondition(sigma,sd)
    raw = physical_step(den,M._bcast(ci,x[0])*x[0],M._bcast(ci,x[2])*x[2],cn,action,memory,cache)
    p,v = M.clean_estimate((x[0],x[2]),raw,cs,co,bound)
    return (p,torch.zeros_like(x[1]),v), []
