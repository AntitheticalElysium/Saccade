"""Bounded audit of the actual guided launcher. No production run is launched.

canonical / unguided / guided: 25 production-shape updates, no checkpoints;
guided-short / resumed-short: same production branches with an explicitly reduced
frame budget, crossing 64 -> 256 and a saved checkpoint;
accept-random: zero optimizer steps, test the existing-checkpoint identity hole.
Instrumentation observes initialization, gradients and returned state only.
"""
import copy
import gc
import hashlib
import importlib
import json
import sys
import shutil
from dataclasses import fields,is_dataclass
from pathlib import Path

import torch

L=importlib.import_module("artifacts.experiments.20261030_p1_guided.train_guided")
TR,D=L.TR,L.D
M=TR.M
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]


def digest(obj):
    h=hashlib.sha256()
    def visit(x):
        if isinstance(x,torch.Tensor):
            a=x.detach().cpu().contiguous()
            h.update(str((a.dtype,tuple(a.shape))).encode());h.update(a.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif is_dataclass(x):
            visit({f.name:getattr(x,f.name) for f in fields(x)})
        elif isinstance(x,dict):
            for k in sorted(x,key=repr):h.update(repr(k).encode());visit(x[k])
        elif isinstance(x,(list,tuple)):
            h.update(type(x).__name__.encode())
            for v in x:visit(v)
        else:h.update(repr(x).encode())
    visit(obj);return h.hexdigest()


def main():
    torch.set_num_threads(6)
    mode=sys.argv[1];tag=sys.argv[2] if len(sys.argv)>2 else mode
    out=HERE/"runs"/tag;out.mkdir(parents=True,exist_ok=False)
    cfg=TR.load_cfg()
    if mode in ("guided-short","resumed-short","resume-existing"):
        cfg=copy.deepcopy(cfg);cfg["p1"]["frames"]=8192;cfg["p1"]["checkpoint_every_fraction"]=.5
        cfg["p1"]["monitor"]["windows"]=4;cfg["optimizer"]["warmup_frames"]=1024
    TR.load_cfg=lambda:copy.deepcopy(cfg)
    original_ctor,original_adam,original_p1=M.M0,torch.optim.AdamW,TR.p1
    holder={};calls=[];gradients=[]
    def ctor(c):
        model=original_ctor(c)
        holder["model"]=model
        holder["initial"]={n:p.detach().cpu().clone() for n,p in model.named_parameters()}
        return model
    M.M0=ctor
    class Adam(original_adam):
        def __init__(self,*a,**kw):super().__init__(*a,**kw);holder["opt"]=self;self.audit_step=0
        def step(self,*a,**kw):
            self.audit_step+=1
            if self.audit_step in (1,2,25):
                groups={}
                for name,p in holder["model"].named_parameters():
                    root="perception.fovea" if name.startswith("perception.fovea.") else name.split(".")[0]
                    if p.grad is not None:groups[root]=groups.get(root,0.)+float(p.grad.detach().float().square().sum())
                gradients.append({"step_in_call":self.audit_step,"norms":{k:v**.5 for k,v in groups.items()},
                                  "learning_rates":[g["lr"] for g in self.param_groups]})
            return super().step(*a,**kw)
    torch.optim.AdamW=Adam
    def wrapped(*a,**kw):
        kw["log_every"]=1
        model=original_p1(*a,**kw)
        delta={}
        for n,p in model.named_parameters():
            root="perception.fovea" if n.startswith("perception.fovea.") else n.split(".")[0]
            delta[root]=delta.get(root,0.)+float((p.detach().cpu()-holder["initial"][n]).double().square().sum())
        calls.append({"model_sha256":digest(model.state_dict()),"optimizer_sha256":digest(holder["opt"].state_dict()),
            "initial_parameters_sha256":digest(holder["initial"]),"cpu_rng_sha256":digest(torch.get_rng_state()),
            "cuda_rng_sha256":digest(torch.cuda.get_rng_state()),"all_trainable":all(p.requires_grad for p in model.parameters()),
            "module_displacement":{k:v**.5 for k,v in delta.items()},"optimizer_steps_in_call":holder["opt"].audit_step})
        return model
    TR.p1=wrapped
    def launcher(until,no_ckpt=False,unguided=False):
        sys.argv=["train_guided",str(out),"--updates",str(until)]
        if no_ckpt:sys.argv+=["--no-checkpoints"]
        if unguided:sys.argv+=["--unguided"]
        L.main()
    if mode=="canonical":TR.p1(cfg,1,out,updates=25,checkpoints=False)
    elif mode=="unguided":launcher(25,True,True)
    elif mode=="guided":launcher(25,True)
    elif mode=="guided-short":launcher(5)
    elif mode=="resumed-short":
        launcher(4)
        holder.clear();gc.collect();torch.cuda.empty_cache()
        launcher(5)
    elif mode=="resume-existing":
        source=HERE/"runs/guided-short_r2"
        shutil.copyfile(source/"identity.json",out/"identity.json")
        shutil.copyfile(source/"ckpt_01.pt",out/"latest.pt")
        launcher(5)
    elif mode=="accept-random":
        (out/"latest.pt").symlink_to(ROOT/"artifacts/saccade_m0/p1_world1/ckpt_10.pt")
        launcher(0)
    else:raise ValueError(mode)
    report={"mode":mode,"production_shape":mode in ("canonical","unguided","guided"),"calls":calls,
            "gradients":gradients,"peak_gib":torch.cuda.max_memory_allocated()/2**30,
            "torch":str(torch.__version__),"cfg":cfg}
    if mode in ("guided-short","resumed-short","resume-existing"):
        ck=torch.load(out/"latest.pt",weights_only=False,map_location="cpu")
        report["saved_state_hashes"]={k:digest(ck[k]) for k in ("model","opt","streams","carry","cache","state","rng")}
        report["saved_progress"]=ck["state"]
    if mode=="accept-random":
        ck=torch.load(out/"latest.pt",weights_only=False,map_location="cpu")
        report.update(accepted_foreign_random_checkpoint=True,checkpoint_progress=ck["state"],
                      restored_model_equals_random_checkpoint=calls[-1]["model_sha256"]==digest(ck["model"]))
    (HERE/f"gpu_{tag}.json").write_text(json.dumps(report,indent=2))
    print("AUDIT_RESULT",json.dumps({"mode":mode,"calls":calls,"peak_gib":report["peak_gib"]}),flush=True)


if __name__=="__main__":main()
