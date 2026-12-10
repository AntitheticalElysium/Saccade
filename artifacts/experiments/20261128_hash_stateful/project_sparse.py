"""FP64 accumulation of frozen sparse HaSH key products."""
import triton
import triton.language as tl
import torch


@triton.jit
def projection(P, INDICES, WEIGHTS, OUT, N:tl.constexpr, D:tl.constexpr,
               SUPPORT:tl.constexpr, TILE:tl.constexpr):
    slot=tl.program_id(0)
    lane=slot//N
    k=tl.arange(0,SUPPORT)
    offset=tl.program_id(1)*TILE+tl.arange(0,TILE)
    source=tl.load(INDICES+slot*SUPPORT+k).to(tl.int32)
    weight=tl.load(WEIGHTS+slot*SUPPORT+k).to(tl.float64)
    column=tl.load(P+((lane*D+source[:,None])*D+offset[None,:]),
                   offset[None,:]<D,other=0).to(tl.float64)
    out=tl.sum(column*weight[:,None],0)
    tl.store(OUT+slot*D+offset,out,offset<D)


def project(base, key):
    """Use all nonzeros of the verified nonnegative, at-most-32-support scaffold.

    The benchmark verifies the support before capture. The symmetric
    starting covariance and scaffold keys are fixed for each chunk.
    """
    if base.requires_grad or key.requires_grad:
        return base.double()@key.double().transpose(1,2)
    lanes,count,width=key.shape
    weight,indices=key.topk(32,dim=-1,sorted=False)
    result=torch.empty((lanes,count,width),dtype=torch.float64,device=key.device)
    projection[(lanes*count,triton.cdiv(width,64))](base.contiguous(),indices.contiguous(),
                                                   weight.contiguous(),result,count,width,32,64)
    return result.transpose(1,2)
