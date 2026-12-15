"""CUDA accuracy checks on nonzero weights, covering spatial and temporal layers."""
from importlib import import_module
import json
import torch
from saccade import model as M
from .fork import E,OUT
from . import pointwise

att=import_module("artifacts.experiments.20261208_ap1_speed_attention.fast")


def delta(ref,got):
    err=(ref-got).float()
    return dict(relative=float(err.norm()/ref.float().norm().clamp_min(1e-9)),
                maximum=float(err.abs().max()),exact=bool(torch.equal(ref,got)))


def main():
    torch.manual_seed(804)
    _,world=E.load_world(torch.device("cuda"))
    den=world.denoiser
    n,t=2,64
    ep=torch.ones(n,t,dtype=torch.long,device="cuda")
    ep[:,32:]=2
    valid=ep>0
    valid[0,:4]=False
    win,times=den._window(t,ep,valid,ep.device)
    test={}
    native=M.Block.forward
    for layer in (0,3):
        b=den.blocks[layer]
        b.requires_grad_(True)
        x=torch.randn(n,t,95,256,device="cuda",requires_grad=True)
        c=tuple(torch.randn(n,t,256,device="cuda",dtype=torch.bfloat16,requires_grad=True) for _ in range(2))
        ang=times.expand(n,-1,-1) if b.temporal else torch.rand(n,t,95,32,device="cuda")
        args=(x,c,ang,win if b.temporal else None,None,den.phys)
        direction=torch.randn_like(x)
        def once():
            with torch.autocast("cuda",dtype=torch.bfloat16):
                z=b(*args)[0]
            grads=torch.autograd.grad(z,(x,*c,*b.parameters()),direction)
            return (z.detach(),*grads)
        M.Block.forward=native
        att.install(False,False)
        ref=once()
        for name in ("point","all","loose"):
            att.install(name!="point",name!="point",strict=name!="loose")
            pointwise.install(True,att.spatial if name!="point" else None)
            got=once()
            parts={label:delta(r,a) for label,r,a in zip(("output","input","physical","glimpse",*dict(b.named_parameters())),ref,got,strict=True)}
            test[f"{layer}_{name}"]=parts
            print(layer,name,parts["output"],max(q["relative"] for q in parts.values()),flush=True)
    (OUT/"blocks.json").write_text(json.dumps(test,indent=2)+"\n")


if __name__=="__main__":
    main()
