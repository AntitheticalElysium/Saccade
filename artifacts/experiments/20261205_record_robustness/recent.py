"""Calibrate the last three record contributions with matched real targets."""
import copy
import importlib
import json

import numpy as np
import torch
from torch import nn

from .probe import D, DEV, H, M, OUT, P, R, TR, Probe

F=importlib.import_module("artifacts.experiments.20261205_pacman_rollout_cause.record_fit")


class Write(nn.Module):
    def __init__(self,channels,width):
        super().__init__()
        self.body=nn.Sequential(nn.Conv2d(2*channels+width,64,3,padding=1),nn.GELU(),nn.Conv2d(64,channels,1))
        nn.init.zeros_(self.body[-1].weight)
        nn.init.zeros_(self.body[-1].bias)

    def forward(self,p,prev,a):
        x=torch.cat((p,prev,a[:,None,None].expand(-1,1,M.N,-1)),dim=-1)
        x=x[:,0].reshape(-1,M.GRID,M.GRID,x.shape[-1]).permute(0,3,1,2)
        return p+self.body(x).permute(0,2,3,1).reshape_as(p)


@torch.no_grad()
def collect(model,cfg):
    eps,sites=F.training_panel(cfg)
    bank=[]
    for j in range(0,len(sites),6):
        b=sites[j:j+6]
        n=len(b)
        rng=np.random.default_rng(122216+j)
        gen=torch.Generator(device=DEV).manual_seed(122217+j)
        focus=D.fixation_prior(rng,(n,H))
        snaps=[]
        for ep,s in b:
            _,key=R.game_pass(model,cfg,eps,ep,rng,[s])
            snaps.append(key[s])
        cache,carry,bp,rec,_=R.stack([R.move(s,DEV) for s in snaps])
        data=TR.tensors(D.gather(eps,[[(ep,i+1,s+t,*focus[i,t]) for t in range(H)] for i,(ep,s) in enumerate(b)]),DEV)
        first=torch.zeros(n,1,device=DEV,dtype=torch.bool)
        prev=prev_fact=None
        with TR.autocast(DEV,cfg):
            observed=model.perception(data["frames"],data["fixation"])
            for t in range(H):
                cut=lambda z:z[:,t:t+1]
                pa,fix=cut(data["prev_action"]),cut(data["fixation"])
                real=M.Percept(*(cut(z) for z in observed.parts()),fix)
                memory=model.belief.memory(bp),rec[:,None]
                p=F.physical(model,cfg,real,pa,memory,fix,cache,gen)
                act=torch.nn.functional.one_hot(pa[:,0],cfg["data"]["actions"])
                if prev is not None:
                    bank.append(tuple(z.float().cpu() for z in (p,prev,real.p,prev_fact,act)))
                cache=M.context_pass(model.denoiser,real.parts(),pa,memory,fix,cache,cfg,gen)
                _,fresh=model.record.scan(model.record.input(real.p),first,rec)
                embed=model.belief.percept_embed(real,fresh)
                belief,carry=model.belief(model.belief.tokens(embed,*(cut(data[k]) for k in ("reward","terminated","action"))),carry)
                bp,rec=belief[:,1:2],fresh[:,0]
                prev,prev_fact=p,real.p
        print("paired write",j+n,len(sites),flush=True)
    return tuple(torch.cat(x,0) for x in zip(*bank))


def fit(initial,bank,is_robust):
    model=copy.deepcopy(initial).to(DEV)
    opt=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=.01)
    gen=torch.Generator().manual_seed(122219)
    for i in range(400):
        ix=torch.randint(len(bank[0]),(32,),generator=gen)
        p,prev,real,prev_fact,a=(z[ix].to(DEV) for z in bank)
        if not is_robust or i%4==0:
            p,prev=real,prev_fact
        output=model(p,prev,a)
        loss=(output-real).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return model.eval()


class Recent(Probe):
    def __init__(self,net,acts,num_actions):
        super().__init__(("age",0,3))
        self.net=net
        self.acts=torch.nn.functional.one_hot(acts,num_actions).float()
        self.t=0
        self.prev=None

    def write(self,rec,generated,real,first):
        p=generated.float()
        prev=p if self.prev is None else self.prev
        corrected=self.net(p,prev,self.acts[:,self.t]).clamp(-3,3)
        super().write(rec,generated,corrected,first)
        self.prev=p
        self.t+=1


@torch.no_grad()
def evaluate(model,cfg,heads):
    eps,sites,positions=F.heldout(cfg)
    reader=R.Tracker().to(DEV).eval()
    reader.load_state_dict(torch.load(R.OUT/"readers.pt",map_location=DEV,weights_only=True)["tracker"])
    rows={name:[] for name in heads}
    for j in range(0,len(sites),6):
        local=sites[j:j+6]
        n=len(local)
        rng=np.random.default_rng(121690+j)
        looks=D.fixation_prior(rng,(n,H))
        warm=[]
        for e,s in local:
            _,w=R.game_pass(model,cfg,eps,e,rng,[s])
            warm.append((*w[s],int(D.episode_fields(eps[e])["actions_taken"][s-1])))
        data=TR.tensors(D.gather(eps,[[(e,i+1,s+t,*looks[i,t]) for t in range(H)] for i,(e,s) in enumerate(local)]),DEV)
        with TR.autocast(DEV,cfg):
            factual=model.perception(data["frames"],data["fixation"])
        for name,head in heads.items():
            probe=None if head is None else Recent(head,data["prev_action"],cfg["data"]["actions"])
            y,_=P.do_roll(model,cfg,warm,factual,data,data["fixation"],"native",121691+j,reader,record_probe=probe)
            rows[name].append(R.gap(y,positions[j:j+n]))
        print("readout",j+n,len(sites),flush=True)
    rows={k:np.concatenate(z) for k,z in rows.items()}
    idx=np.random.default_rng(121692).integers(len(sites),size=(4096,len(sites)))
    result={}
    for k,z in rows.items():
        hit=z<=8
        d=hit.astype(float)-(rows["native"]<=8)
        result[k]=dict(hits=hit.mean(0).tolist(),delta=d.mean(0).tolist(),
                       interval=np.quantile(d[idx].mean(1),[.025,.975],axis=0).T.tolist())
    np.savez(OUT/"recent_rows.npz",**rows,sites=np.array(sites))
    return result


def main():
    torch.set_num_threads(2)
    model,cfg=R.load()
    torch.manual_seed(122218)
    base=Write(cfg["perception"]["periphery"]["token_dim"],cfg["data"]["actions"])
    bank=collect(model,cfg)
    nets={"native":None,"clean":fit(base,bank,False),"recent":fit(base,bank,True)}
    result=evaluate(model,cfg,nets)
    (OUT/"recent.json").write_text(json.dumps(result,indent=2)+"\n")
    print({k:(v["hits"][-1],v["interval"][-1]) for k,v in result.items()},flush=True)
    torch.save(nets["recent"].state_dict(),OUT/"recent.pt")


if __name__=="__main__":
    main()
