"""On the detached gaze path, fuse the two adaLN operations around native RMSNorm."""
import torch
import triton
import triton.language as tl

from saccade import gaze_rollout as GR
from .rotary import _rounded_bf16

reference = GR.current_tokens


@triton.jit
def _combine(x, m, y, out, n, rows: tl.constexpr, width: tl.constexpr,
             stride_m: tl.constexpr, stride_y: tl.constexpr,
             residual: tl.constexpr, block: tl.constexpr):
    i = tl.program_id(0) * block + tl.arange(0, block)
    valid = i < n
    batch = i // (rows * width)
    col = i % width
    src = tl.load(x+i, valid, other=0.)
    mod = tl.load(m+batch*stride_m+col, valid, other=0.).to(tl.float32)
    if residual:
        update = tl.load(y+i, valid, other=0.).to(tl.float32)
        z = src + _rounded_bf16(mod*update).to(tl.float32)
    else:
        shift = tl.load(y+batch*stride_y+col, valid, other=0.).to(tl.float32)
        z = src * _rounded_bf16(mod+1.).to(tl.float32) + shift
    tl.store(out+i, z, valid)


def apply(x, m, y, residual):
    if (x.dtype != torch.float32 or m.dtype != torch.bfloat16 or y.dtype != torch.bfloat16
            or x.ndim != 4 or x.shape[1] != 1 or not x.is_contiguous() or m.stride(-1)!=1
            or m.shape != (x.shape[0],1,1,x.shape[-1])
            or (residual and (not y.is_contiguous() or y.shape!=x.shape))
            or (not residual and (y.stride(-1)!=1 or y.shape!=m.shape))):
        return x+m*y if residual else x*(1+m)+y
    n=x.numel()
    out=torch.empty_like(x)
    _combine[(triton.cdiv(n,512),)](
        x, m, y, out, n, x.shape[-2], x.shape[-1], m.stride(0), y.stride(0),
        residual, 512, enable_fp_fusion=False)
    return out


def current_tokens(den,base,belief,rotary):
    if not belief.is_cuda or torch.is_grad_enabled():
        return reference(den,base,belief,rotary)
    coarse,light,*mods=base
    x=torch.cat((coarse,light,belief+den.kind[3]),-2)
    for block,mod in zip(den.blocks,mods):
        shift,scale,gate,shift2,scale2,gate2=mod.chunk(6,-1)
        h=apply(block.n1(x),scale,shift,False)
        attn=block.attn
        q,k,v=(z.transpose(-3,-2) for z in attn.qkv(h).unflatten(-1,(3,attn.H,attn.hd)).unbind(-3))
        q,k=attn.qn(q),attn.kn(k)
        if not block.temporal:
            q,k=GR.rotate(q,*rotary),GR.rotate(k,*rotary)
        x=apply(x,gate,attn.attend(q,k,v),True)
        h=apply(block.n2(x),scale2,shift2,False)
        x=apply(x,gate2,block.mlp(h),True)
    return den.final_norm(x)[:,0,:GR.M.N]


def install():
    GR.current_tokens=current_tokens
