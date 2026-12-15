"""Evaluate Guo et al.'s complete real bases as signed Walsh-Hadamard transforms."""
import numpy as np
import torch
import triton
import triton.language as tl
from .bank import certificate, CAPACITY


def factors(capacity=CAPACITY, q=16):
    """The first basis is the identity. Logical output index is the bank's row ID."""
    d=q*q
    mul,tr=certificate.field(q)
    x,y=np.indices((q,q)).reshape(2,-1)
    rng=np.random.default_rng(90213)
    tables=[]
    for start in range(d,capacity,d):
        coefficient=start//d
        inverse=np.flatnonzero(mul[coefficient]==1).item()
        sign=(1-2*tr[mul[inverse,mul[x,y]]]).astype(np.int8)
        bits=np.arange(q.bit_length()-1)
        def dual(v):
            return (tr[mul[mul[inverse,v[:,None]],1<<bits[None,:]]] * (1<<bits)).sum(1)
        index=dual(y)*q+dual(x)
        n=min(d,capacity-start)
        perm=np.r_[rng.permutation(n),np.arange(n,d)]
        tables.append((sign,sign[perm],index[perm].astype(np.int32)))
    return tables


@triton.jit
def _energies(X,V,Signs,OutSigns,Order,Result, C:tl.constexpr, BLOCK:tl.constexpr):
    batch=tl.program_id(0)
    tile=tl.program_id(1)
    r=tl.arange(0,256)
    c=tile*BLOCK+tl.arange(0,BLOCK)
    z=tl.load(X+(batch*256+r[:,None])*C+c[None,:],c[None,:]<C,0).to(tl.float32)
    z*=tl.load(Signs+r).to(tl.float32)[:,None]
    for bit in tl.static_range(8):
        other_row=r^(1<<bit)
        indices=other_row[:,None]+tl.full((256,BLOCK),0,tl.int32)
        other=tl.gather(z,indices,0)
        z=tl.where(((r&(1<<bit))==0)[:,None],z+other,other-z)
    index=tl.load(Order+r)[:,None]+tl.full((256,BLOCK),0,tl.int32)
    projected=tl.gather(z,index,0)*(tl.load(OutSigns+r).to(tl.float32)[:,None]*0.0625)
    target=tl.load(V+batch*C+c,c<C,0).to(tl.float32)
    resid=projected-target[None,:]
    sumsq=tl.sum(tl.where(c[None,:]<C,resid*resid,0.),1)
    tl.store(Result+(batch*tl.num_programs(1)+tile)*256+r,sumsq)


def device_factors(device):
    return [[torch.as_tensor(x,device=device) for x in table] for table in factors()]


def energy(matrix,value,factor,block=16):
    """Return energies of all 256 rows in one complete basis for each store."""
    B,d,C=matrix.shape
    assert d==256 and matrix.is_contiguous() and value.is_contiguous()
    tiles=triton.cdiv(C,block)
    part=torch.empty((B,tiles,256),dtype=torch.float32,device=matrix.device)
    _energies[(B,tiles)](matrix,value,*factor,part,C,block,num_warps=4)
    return part.sum(1)
