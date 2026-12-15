"""Bounded graph/state checks on base weights. No optimizer steps or training checkpoints."""
import copy
import importlib
import json
from pathlib import Path

import numpy as np
import torch

E=importlib.import_module("artifacts.experiments.20261030_m05_guided_fovea.evaluate")
F=importlib.import_module("artifacts.experiments.20261030_m05_guided_fovea.finetune")
D,M,TR=E.D,E.M,E.TR
OUT=Path(__file__).resolve().parent
torch.set_num_threads(6)
res={}


def save():
    (OUT/"gpu_checks.json").write_text(json.dumps(res,indent=2)+"\n")


ck=torch.load(F.BASE,map_location="cpu",weights_only=False,mmap=True)
cfg=copy.deepcopy(ck["cfg"])
model=M.M0(cfg).cuda()
model.load_state_dict(ck["model"])
opt=torch.optim.AdamW(model.param_groups(),lr=cfg["optimizer"]["lr"])
opt.load_state_dict(ck["opt"])
res["all_parameters_trainable"]=all(p.requires_grad for p in model.parameters())
res["adam_moments_load"]=True
del opt
split=D.load_split(cfg);off=D.frame_offsets(split["train"])
place=np.load(F.PLACE)
chunks={}
for arm in ("random","guided"):
    stream=F.FT2.GuidedStreams(split["train"],16,8,1,targets_offsets=off,place=place if arm=="guided" else None)
    stream.load_state(copy.deepcopy(ck["streams"]))
    chunks[arm]=stream.next(16)
rows=np.where((chunks["random"]["fixation"][:,8:]!=chunks["guided"]["fixation"][:,8:]).any((1,2)))[0][:2]
assert len(rows)
carry=tuple(M.MambaCarry(c.conv.cuda(),c.ssm.cuda()) for c in ck["carry"])
cache=ck["cache"].cuda()
targets=np.load(TR.ROOT/cfg["p1"]["out_dir"]/"targets/change_targets.npy",mmap_mode="r")
named=list(model.named_parameters());pars=[p for _,p in named]
rngs=[]
for arm in ("random","guided"):
    torch.set_rng_state(ck["rng"]["cpu"].cpu());torch.cuda.set_rng_state(ck["rng"]["cuda"].cpu())
    model.zero_grad(set_to_none=True)
    terms,_,_=TR.p1_losses(model,D.select(chunks[arm],rows),M.carry_rows(carry,rows),cache[rows],targets,cfg)
    if arm=="guided":
        routes={}
        for loss in terms:
            grads=torch.autograd.grad(terms[loss],pars,allow_unused=True,retain_graph=True)
            squares={}
            for (name,_),g in zip(named,grads):
                if g is not None:squares[name.split('.')[0]]=squares.get(name.split('.')[0],0.)+float(g.float().square().sum())
            routes[loss]={k:v**.5 for k,v in squares.items()}
            del grads
        res["raw_gradient_norms_by_route"]=routes
        assert all(routes['g1'].get(k,0)>0 for k in ('perception','belief','denoiser'))
        assert routes['tsp'].get('perception',0)>0 and routes['tsp'].get('belief',0)>0
        assert routes['rec'].get('perception',0)>0
        assert not routes['rec'].get('denoiser',0) and not routes['tsp'].get('denoiser',0)
    total=model.harmoniser(TR.groups(terms))
    total.backward()
    module_sq={}
    for name,p in named:
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()
            module_sq[name.split('.')[0]]=module_sq.get(name.split('.')[0],0.)+float(p.grad.float().square().sum())
    clip_norm=float(torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['optimizer']['grad_clip']))
    res[arm]={"total_loss":float(total.detach()),"raw_module_gradient_norms":{k:v**.5 for k,v in module_sq.items()},
              "global_gradient_norm":clip_norm,"all_finite":True}
    rngs.append(torch.cuda.get_rng_state().clone())
    del terms,total
res['matched_cuda_rng']=torch.equal(*rngs)
model.zero_grad(set_to_none=True);model.eval().requires_grad_(False)
save()

# Check exactly which input the proposed memory intervention changes.
L=E.S.first_episodes(dict(np.load(TR.ROOT/'artifacts/eda/s0/s0_dev_labels.npz')),3)
rule={int(k):tuple(v) for k,v in json.loads((E.PM.HERE/'map.json').read_text())['rule'].items()}
enc=E.EV.encode_with(model,L,cfg,E.PM.window_of_state(L,rule))
contexts=E.CAT.contexts(L,enc,np.random.default_rng(2031))[0]
e,t,*_=next(r for r in contexts['drink'] if r[1]>=E.P)
a=E.IP.row_inputs(model,cfg,enc[e],t,{'rerun':True},None)
b=E.IP.row_inputs(model,cfg,enc[e],t,{'rerun':True,'noop':True},None)
b['pa']=b['pa'].clone();b['pa'][-1]=enc[e]['prev_action'][t]
res['memory_intervention']={'context':[e,t],
    'visual_inputs_identical':all(torch.equal(a[k],b[k]) for k in ('p','g','v','fix')),
    'denoiser_action_identical':torch.equal(a['pa'],b['pa']),
    'earlier_belief_max_difference':float((a['bp'][:-1]-b['bp'][:-1]).abs().max()),
    'current_belief_max_difference':float((a['bp'][-1]-b['bp'][-1]).abs().max())}
res['peak_gpu_gib']=torch.cuda.max_memory_allocated()/2**30
save()
print(json.dumps(res,indent=2),flush=True)
