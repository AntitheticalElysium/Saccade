"""CPU-only oracle checks for split attention, trained mask semantics, and Triton math."""
import json
import os
from pathlib import Path

import torch
import torch.nn.functional as F
import triton

from . import fast
from saccade import model as M

HERE = Path(__file__).resolve().parent


def error(got, expected):
    delta = (got.detach().float() - expected.detach().float())
    return {"relative_l2": float(delta.norm() / expected.detach().float().norm().clamp_min(1.e-10)),
            "max_abs": float(delta.abs().max())}


def check_attention(amp, temporal, past):
    batch, length, tokens, width = 2, 9, 95, 256
    x = torch.randn(batch,length,tokens,width,requires_grad=True)
    angle = torch.randn(batch,length,tokens,32)
    indices = torch.cat((torch.arange(M.N), torch.arange(M.N+M.G,tokens)))
    block = M.Block(width,4,688,temporal)
    block.past = past
    time = torch.arange(length)
    slots = time[:,None] - torch.arange(4,-1,-1)
    allowed = (slots >= 0).repeat(batch,1,1)
    allowed[0,:4] &= slots[:4]>=2
    allowed[1,4:] &= slots[4:]>=4
    allowed[..., -1] = True
    win = slots.clamp_min(0), allowed
    with torch.autocast("cpu",dtype=torch.bfloat16,enabled=amp):
        if temporal:
            ref, _ = fast.NATIVE_TIME(block,x,angle[:,:,0],win,phys=indices)
            got, _ = fast.dense_time(block,x,angle[:,:,0],win,phys=indices)
        else:
            q,k,v = block.attn.project(x,angle)
            qp,kp,vp = [t.index_select(-2,indices) for t in (q,k,v)]
            p = block.attn.attend(qp,kp,vp)
            g = block.attn.attend(q[...,M.N:M.N+M.G,:],k,v)
            ref = torch.cat((p[:,:,:M.N],g,p[:,:,M.N:]),2)
            got, cache = fast.spatial(block,x,angle,indices)
            assert torch.equal(cache[0],kp) and torch.equal(cache[1],vp)
    assert torch.equal(got,ref)
    params = {"input": x, **dict(block.attn.named_parameters())}
    dy = torch.randn_like(ref)
    reference = torch.autograd.grad(ref,tuple(params.values()),dy)
    result = torch.autograd.grad(got,tuple(params.values()),dy)
    gradients = {k:error(v,r) for k,v,r in zip(params,result,reference,strict=True)}
    for name,metrics in gradients.items():
        tolerance = .01 if amp else 1.e-5
        assert metrics["relative_l2"] < tolerance, (name,metrics)
    return {"forward":error(got,ref),"gradients":gradients}


def check_qk(dtype, temporal, strict=False):
    """Test native FP32 intermediate values even when the input/projected output use BF16.

    The CPU Triton interpreter truncates implicit BF16 stores. Capture the values before
    the final store and use torch's round-to-nearest-even casts at those two boundaries.
    The real compiled PTX uses cvt.rn.bf16x2.f32.
    """
    batch, length, tokens, heads, width = 1, 3, 95, 4, 64
    raw = torch.randn(batch,length,tokens,3,heads,width,dtype=dtype,requires_grad=True)
    theta = torch.randn(batch,length,1 if temporal else tokens,width//2).expand(-1,-1,tokens,-1)
    weights = [torch.randn(width,requires_grad=True) for _ in range(2)]
    q,k,v = raw.unbind(-3)
    projected = torch.float32 if strict else dtype
    expected = tuple(M.rope(F.rms_norm(z.float(),(width,),w),theta.unsqueeze(-2)).to(projected)
                     for z,w in zip((q,k),weights,strict=True)) + (v,)
    grid = triton.cdiv(q.numel()//width,fast.ROWS), 2
    inputs = (raw, *weights, theta.cos().contiguous(),theta.sin().contiguous())
    shape = (q.numel()//width,heads,width,fast.ROWS)
    q_out,k_out = [torch.empty(q.shape) for _ in range(2)]
    options = dict(num_warps=4, enable_fp_fusion=False)
    fast._norm_rotary[grid](*inputs,q_out,k_out,*shape,**options)
    result = q_out.to(projected),k_out.to(projected),v
    grads = tuple(torch.randn(z.shape,dtype=z.dtype) for z in result)
    ref = torch.autograd.grad(expected,(raw,*weights),grads)
    dx = torch.empty_like(raw,dtype=torch.float32)
    dw = torch.empty(*grid,width)
    fast._norm_rotary_backward[grid](*inputs,*grads,dx,dw,*shape,**options)
    calculated = dx.to(dtype), *dw.sum(0).unbind()
    scores = {k:error(g,r) for k,g,r in zip(("q","k","v","dx","dqw","dkw"),
                                              (*result,*calculated),(*expected,*ref),strict=True)}
    for name,metrics in scores.items():
        assert metrics["relative_l2"] < (2.e-4 if dtype==torch.bfloat16 else 2.e-6), (name,metrics)
    return scores


def main():
    assert os.environ.get("TRITON_INTERPRET")=="1", "Run in the CPU interpreter"
    torch.set_num_threads(2)
    torch.manual_seed(7210)
    report = {}
    for strict in (False,True):
        fast.install(strict=strict)
        for dtype in (torch.float32,torch.bfloat16):
            for temporal,past in ((False,False),(True,False),(True,True)):
                result = check_attention(dtype==torch.bfloat16,temporal,past)
                report[f"attention_{dtype}_{temporal}_{past}_strict{strict}"] = result
            for temporal in (False,True):
                result = check_qk(dtype,temporal,strict)
                report[f"normalized_rotary_{dtype}_{temporal}_strict{strict}"] = result
    (HERE / "parity.json").write_text(json.dumps(report,indent=2)+"\n")
    for k,v in report.items():
        print(k,max(metrics["relative_l2"] for metrics in v.get("gradients",v).values()))


if __name__=="__main__":
    main()
