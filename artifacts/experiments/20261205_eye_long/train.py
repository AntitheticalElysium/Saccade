"""Grow the labelled tape while continuing a frozen P1.5 eye."""
import copy
import importlib
import json
from pathlib import Path
import time

import numpy as np
import torch

L=importlib.import_module("artifacts.experiments.20261205_eye_rare_credit.live")
S=importlib.import_module("artifacts.experiments.20261205_eye_rare_credit.split_head")
B=importlib.import_module("artifacts.experiments.20261205_eye_budget.live_steps")
T=importlib.import_module("artifacts.experiments.20261205_ap1_eye_schedule.supervision")
R,V,DEV=L.R,L.V,L.DEV
OUT=Path(__file__).resolve().parent/"run"
ROUNDS=8


class Dense4(V.Policy):
    def feedback(self,model,cfg,data,obs,ri,rs,t,cache,carry,inputs,mem,step):
        row=torch.arange(len(t),device=DEV)
        rows=row if step%8==3 else row[data["reward"][row,t+1]<R.RISK]
        if step<2 or len(rows)==0:
            return
        windows=torch.as_tensor(np.stack([self.random.permutation(49)[:4] for _ in rows]),device=DEV)
        probe=torch.as_tensor(self.random.integers(49,size=len(rows)),device=DEV)
        dense=L.reward_scores(model,data,obs,rs,rows,t[rows],carry)
        sparse=V.L.scores(model,cfg,obs,data,ri,rs,rows,t[rows],windows,probe,self.seed+step,
                          tuple(z[rows] for z in inputs),tuple(z[rows] for z in mem),cache,carry)
        x=self.x[rows].half()
        vx=x.gather(1,windows[...,None].expand(-1,-1,x.shape[-1]))
        rare=data["reward"][rows,t[rows]+1]<R.RISK
        self.labels[0].append(tuple(z.cpu() for z in (x,vx,dense.float(),sparse.float(),rare)))


def sites(cfg):
    eps=[e for e in R.D.load_split(cfg)["train"] if e.T>=256]
    order=np.random.default_rng(120396).permutation(len(eps))
    selected=[]
    rng=np.random.default_rng(122583)
    for i in order[1300:]:
        ep=eps[i]
        t=R.D.episode_fields(ep)["rewards"].numpy()
        if len(selected)%2==0:
            negative=np.flatnonzero(t[48:192]<R.RISK)+48
            if len(negative)==0:
                continue
            start=int(rng.choice(negative))-int(rng.integers(12,42))
        else:
            start=int(rng.integers(24,140))
        selected.append((ep,start))
        if len(selected)==48*ROUNDS:
            break
    assert len(selected)==48*ROUNDS
    return selected


@torch.no_grad()
def collect(model,cfg,teacher,head,panel,round_id):
    eps,starts=zip(*panel)
    starts=np.asarray(starts)
    tape=[]
    for i in range(0,len(eps),6):
        rows=np.arange(i,min(i+6,len(eps)))
        p=Dense4(model,[head],[.8],122584+round_id*100+i,True)
        R.run_batch(model,cfg,teacher,{},eps,rows,starts[rows],np.full(len(rows),-1),64,("uniform",),None,False,
                    tiles=True,policy_state=p,score_predictions=False)
        tape.extend(p.labels[0])
    return L.pack(tape)


def fit(head,fresh,anchor,opt,seed,dense):
    rng=torch.Generator().manual_seed(seed)
    for _ in range(100):
        total=0
        for rows in (fresh,anchor):
            ids=torch.randint(len(rows[0]),(16,),generator=rng)
            x,v,y,w=(z[ids].to(DEV).float() for z in rows[:4])
            if rows is fresh:
                x,y=(x,y) if dense else (v,w[...,0])
                w=w[...,1]
            q=head.net((x-head.mean)/head.std)[...,0]
            z=head.net((v-head.mean)/head.std)[...,1]
            centre=lambda a:a-a.mean(1,keepdim=True)
            total=total+((centre(q)-centre(y)/head.scale[0]).square().mean()+
                         (centre(z)-centre(w)/head.scale[1]).square().mean())/4
        opt.zero_grad(set_to_none=True)
        total.backward()
        torch.nn.utils.clip_grad_norm_(head.net.parameters(),1,error_if_nonfinite=True)
        opt.step()
    return float(total.detach())


def val_series(head,raw,x,reference):
    pred=V.D.F.predictions(x,head.net.cpu(),head.mean.cpu(),head.std.cpu())
    head.net.to(DEV)
    p=.8*V.D.F.policy(pred,"joint",.125).numpy()+.2/49
    d=((p-reference)[...,None]*raw["value"]).sum(1)
    return [float(d[raw["rows"][:,2]>0,1].mean()),float(d[raw["rows"][:,3]>0,0].mean())]


def save(head,opt,tag):
    path=OUT/f"{tag}.pt"
    temp=path.with_suffix(".partial")
    torch.save(dict(head=head.net.state_dict(),mean=head.mean,std=head.std,scale=head.scale,optimizer=opt.state_dict()),temp)
    temp.replace(path)


def main():
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    model,cfg,teacher=V.load_world("mature")
    model.requires_grad_(False)
    initial=L.load_head(L.OUT/"head_49_49_120501.pt")
    heads={k:copy.deepcopy(initial) for k in ("dense","sparse")}
    opts={k:torch.optim.AdamW(h.net.parameters(),lr=5e-5,weight_decay=.05) for k,h in heads.items()}
    anchor=S.broad(initial)
    raw,x,_=T.load()
    q=V.D.F.predictions(x["val"],initial.net.cpu(),initial.mean.cpu(),initial.std.cpu())
    reference=.8*V.D.F.policy(q,"joint",.125).numpy()+.2/49
    panel=sites(cfg)
    tape=[]
    results=[]
    # Complete ledger entries identify the last internally consistent resume point.
    ledger=OUT/"rounds.json"
    if ledger.exists():
        results=json.loads(ledger.read_text())
        for r in range(1,len(results)+1):
            tape.append(torch.load(OUT/f"tape_{r}.pt",map_location="cpu",weights_only=True))
        for k in heads:
            tag=OUT/f"{k}_{len(results)*100}.pt"
            ck=torch.load(tag,map_location=DEV,weights_only=True)
            heads[k].net.load_state_dict(ck["head"])
            opts[k].load_state_dict(ck["optimizer"])
    for i in range(len(results),ROUNDS):
        t=time.monotonic()
        new=collect(model,cfg,teacher,heads["dense"],panel[48*i:48*(i+1)],i)
        torch.save(new,OUT/f"tape_{i+1}.pt")
        tape.append(new)
        replay=L.pack(tape)
        row=dict(round=i+1,head_updates=(i+1)*100,fresh_sites=len(new[0]),total_sites=len(replay[0]),
                 negative_sites=int(replay[-1].sum()),episodes=(i+1)*48)
        for k,head in heads.items():
            row[k]=dict(loss=fit(head,replay,anchor,opts[k],122585+i,k=="dense"),
                        validation=val_series(head,raw["val"],x["val"],reference))
            save(head,opts[k],f"{k}_{row['head_updates']}")
        row["seconds"]=time.monotonic()-t
        results.append(row)
        part=ledger.with_suffix(".partial")
        part.write_text(json.dumps(results,indent=2)+"\n")
        part.replace(ledger)
        print(row,flush=True)


if __name__=="__main__":
    main()
