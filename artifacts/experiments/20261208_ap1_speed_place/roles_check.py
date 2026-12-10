"""Check role-specific gradient routing at FP32 and BF16 autocast."""
from contextlib import nullcontext
from importlib import import_module
import json
from pathlib import Path
from types import MethodType

import torch

from saccade import model as M, train as T
from .roles import share


def compare(mamba3):
    cfg = T.load_cfg()
    cfg["belief"].update(backend="reference",layers=2)
    if mamba3:
        cfg["belief"].update(mixer="mamba3",mamba3={"chunk_size":64})
    torch.manual_seed(155)
    b = M.Belief(cfg)
    if mamba3:
        ref = import_module("artifacts.experiments.20261119_increment_localization.localize")
        for mixer in b.mixers:
            mixer.forward=MethodType(ref.mamba3_cpu,mixer)
    p = M.Percept(torch.randn(2,8,81,16,requires_grad=True), torch.randn(2,8,9,64,requires_grad=True),
                  torch.randn(2,8,8,requires_grad=True), torch.randint(1,8,(2,8,2)))
    carry = b.initial(2)
    extras = [torch.randn(2,8), torch.zeros((2,8),dtype=torch.bool), torch.randint(17,(2,8))]

    def run(dtype,shared):
        b.zero_grad(set_to_none=True)
        for z in p.parts():
            z.grad=None
        with share(b,dtype) if shared else nullcontext(), torch.autocast("cpu",dtype=torch.bfloat16,enabled=dtype is not None):
            emb = b.percept_embed(p)
            a,_ = b(b.tokens(emb,*extras),carry)
            aux = b.percept_embed(p.replace(*(z.detach() for z in p.parts())))
            a_d,_ = b(b.tokens(aux,*extras),carry)
            ordinary = torch.sum(a.square())
            additional = .03*a_d.sin().sum()+.9*aux.cos().sum()
        blocked = torch.autograd.grad(additional,p.parts(),allow_unused=True,retain_graph=True)
        assert all(v is None or v.count_nonzero()==0 for v in blocked)
        loss=ordinary+additional
        loss.backward()
        return {"loss":loss.detach(),**{k:t.grad for k,t in b.named_parameters() if t.grad is not None},
                **{str(i):z.grad for i,z in enumerate(p.parts())}}

    for dtype in (None,torch.bfloat16):
        y=run(dtype,False)
        z=run(dtype,True)
        assert y.keys()==z.keys()
        errors = {k:float((v-z[k]).abs().max()) for k,v in y.items() if not torch.equal(v,z[k])}
        yield {"mamba":3 if mamba3 else 2, "autocast":str(dtype), "checked":len(y),
               "extra_encoder_grad":False, "errors":errors}


if __name__=="__main__":
    torch.set_num_threads(1)
    checked = [test for use_m3 in (False,True) for test in compare(use_m3)]
    print(json.dumps(checked),flush=True)
    Path(__file__).with_name("roles_check.json").write_text(json.dumps(checked,indent=2)+"\n")
