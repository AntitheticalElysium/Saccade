"""Exact carry refactoring at short chunks; old split-prior state and its gradients remain valid."""
import inspect
import json
from pathlib import Path
import tempfile
import textwrap

import numpy as np
import torch
from saccade import model as M,train as T
from .panel import OUT,OLD,CK,compress

ORIGINAL=M.PlaceMemory.solve

def install():
    original=inspect.getsource(ORIGINAL)
    old='''W2n = torch.where(cs, Wc, W0.expand_as(Wc)) + (R * sel[..., None]).transpose(1, 2).float() @ U.transpose(1, 2).float()
            Wdn = W2n - W0 @ (lam * Pn).float()'''
    new='''if E < Dm:
                # lambda Pn = lambda Pbase - lambda Us Us^T. Cancel the base
                # prior symbolically, then apply its remaining low-rank correction.
                update = (R * sel[..., None]).transpose(1, 2).float() + W0 @ (lam * Us).float()
                Wdn = torch.baddbmm(torch.where(cs, Wdc, 0.), update, U.transpose(1, 2).float())
            else:
                W2n = torch.where(cs, Wc, W0.expand_as(Wc)) + (R * sel[..., None]).transpose(1, 2).float() @ U.transpose(1, 2).float()
                Wdn = W2n - W0 @ (lam * Pn).float()'''
    assert original.count(old)==1
    ns=dict(vars(M));exec(compile(textwrap.dedent(original.replace(old,new)),'<short-carry>','exec'),ns)
    M.PlaceMemory.solve=ns['solve']


def parity():
    cfg=T.load_cfg();torch.manual_seed(5322)
    model=M.M0(cfg);model.load_state_dict(torch.load(CK,map_location='cpu',weights_only=False,mmap=True)['model'])
    mem=model.denoiser.place.cuda();s=0;n=2;d=256;v=M.SLOTS*mem.c;steps=64
    device='cuda';uid=torch.ones((n,steps),device=device,dtype=torch.long)
    uid[1,26:]=2
    valid=torch.ones_like(uid,dtype=torch.bool)
    euid=uid.clone();euid[1,26:30]=1
    wrote=torch.ones_like(valid);wrote[1,26:30]=False
    def rand(*shape):return torch.randn(*shape,device=device)
    pos=torch.randint(-5,5,(n,steps,2),device=device)
    k=mem.feature(s,mem.location.phase(pos)).detach()
    q=mem.feature(s,mem.location.phase(torch.roll(pos,7,1))).detach()
    target=rand(n,steps,v);weight=rand(n,steps).exp();history=k[:,::3].double()
    P=torch.linalg.inv(mem.lam*torch.eye(d,device=device)+history.transpose(1,2)@history)
    st={'P':P,'Wd':rand(n,v,d)*.05,'uid':torch.ones(n,device=device,dtype=torch.long)}
    oldprior=mem.stores[s].W2_0.detach().clone()
    direction=rand(n,steps,v)
    data=[]
    for alt in (False,True):
        if alt:install()
        states=st;g=[];reads=[]
        for t in range(4):
            with torch.no_grad():mem.stores[s].W2_0.copy_(oldprior*(1+t*.03)+.0001*t)
            args=[z.detach().clone().requires_grad_() for z in (k,target,weight,q)]
            out,states,_=mem.solve(s,*args[:3],wrote,euid,uid,valid,states,args[3],steps-8)
            grad=torch.autograd.grad((out*direction).sum(),[*args,mem.stores[s].W2_0])
            g.extend(z.detach().cpu() for z in grad);reads.append(out.detach().cpu())
        data.append((reads,g,states['Wd'].cpu(),states['P'].cpu()))
    def relative(a,b):return float((a.double()-b.double()).norm()/a.double().norm().clamp_min(1e-16))
    report={"read":[relative(x,y) for x,y in zip(data[0][0],data[1][0])],
            "grad_max_relative":max(relative(x,y) for x,y in zip(data[0][1],data[1][1])),
            "Wd":relative(data[0][2],data[1][2]),"P":relative(data[0][3],data[1][3])}
    assert max(report['read'])<1e-4 and report['grad_max_relative']<1e-3
    (OUT/'carry_parity.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report,flush=True)


def timing(mode):
    cfg=T.load_cfg();device=torch.device('cpu')
    saved=torch.load(OLD/'native/latest.pt',map_location='cpu',mmap=True,weights_only=False)
    eye=saved['fixation_controller']; assert eye['initialized'] and eye['served_version']
    for key in ('rung','last_validation_frame'):eye.pop(key,None)
    eye.update(settings=cfg['fixation']['predictive_eye'],trace_rows=0,log_bytes=0)
    saved.update(cfg=cfg,provenance=T.run_provenance(cfg),state=dict(frames=12488*1024,update=12488,next_ckpt=1))
    if mode=='carry':install()
    if mode=='pca128':
        # Rebuild a checkpoint at the exact staged training counters and eye state.
        model=M.M0(cfg);model.load_state_dict(saved['model']);compress(model.denoiser.place,128)
        saved['model']=model.state_dict();saved['place']=model.denoiser.place.empty(16,8,device)
        assert not saved['opt']['state']
        original=M.PlaceMemory.__init__
        def init(self,config):
            original(self,config);compress(self,128)
        M.PlaceMemory.__init__=init
        del model
    with tempfile.TemporaryDirectory(prefix='ap1-geometry-cost-') as tmp:
        path=Path(tmp);T.atomic_checkpoint(saved,path/'latest.pt')
        seed=saved['world_seed'];del saved,eye
        T.p1(cfg,seed,path,updates=12505,checkpoints=False,log_every=1)
        rows=[json.loads(s) for s in (path/'log.jsonl').read_text().splitlines()]
    times={str(sh):[r['sec_per_update'] for r in rows if r.get('steps')==sh][1:] for sh in (64,256)}
    means={k:float(np.mean(v)) for k,v in times.items()}
    out=dict(seconds=times,means=means,training_hours=(12500*means['64']+3125*means['256'])/3600,
             peak_gib=max(r.get('peak_gib',0) for r in rows))
    (OUT/f'cost_{mode}.json').write_text(json.dumps(out,indent=2)+'\n')
    print(out)
if __name__=='__main__':
    import sys
    torch.set_num_threads(2)
    if sys.argv[1]=='parity':parity()
    else:timing(sys.argv[1])
