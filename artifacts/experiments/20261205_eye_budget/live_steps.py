"""Separate teacher coverage from optimizer work on one replay of gaze histories."""
import copy
import importlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

ARGS=sys.argv[1:]
L=importlib.import_module("artifacts.experiments.20261205_eye_rare_credit.live")
S=importlib.import_module("artifacts.experiments.20261205_eye_rare_credit.split_head")
T=importlib.import_module("artifacts.experiments.20261205_ap1_eye_schedule.supervision")
R,V,D,DEV=L.R,L.V,L.D,L.DEV
OUT=Path(__file__).resolve().parent/"run"


def reward_for(model,data,obs,rs,rows,times,carry,windows,return_features=False):
    n=windows.shape[1]
    row,time=rows.repeat_interleave(n),times.repeat_interleave(n)
    fix=R.C.CENTRES.to(DEV)[windows.flatten()]
    crop=R.M.crop(data["frames"][row,time],fix)
    g=model.perception.sharp(crop)
    p=R.M.Percept(obs.p[row,time],g,obs.v[row,time],fix)
    x=model.belief.percept_embed(p,rs[row,time])
    tok=model.belief.tokens(x[:,None],*(data[k][row,time,None] for k in ("reward","terminated","action")))
    y,_=model.belief(tok,R.M.carry_rows(carry,row))
    out=model.outcome.reward_logp(model.outcome.features(y[:,1],None),data["reward"][row,time+1])
    if return_features:
        return tuple(z.reshape(len(rows),n,*z.shape[1:]) for z in (g,y,out))
    return out.reshape(len(rows),n)


class Tape(V.Policy):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.cost=[]

    def feedback(self,model,cfg,data,obs,ri,rs,t,cache,carry,inputs,mem,step):
        row=torch.arange(len(t),device=DEV)
        at=row if step%8==3 else row[data["reward"][row,t+1]<R.RISK]
        if step<2 or len(at)==0:
            return
        loc=torch.as_tensor(np.stack([self.random.permutation(49)[:10] for _ in at]),device=DEV)
        target=torch.as_tensor(self.random.integers(49,size=len(at)),device=DEV)
        events=[torch.cuda.Event(enable_timing=True) for _ in range(5)]
        events[0].record()
        reward=reward_for(model,data,obs,rs,at,t[at],carry,torch.arange(49,device=DEV).expand(len(at),-1))
        events[1].record()
        paired=reward_for(model,data,obs,rs,at,t[at],carry,loc[:,:4])
        events[2].record()
        visual=[]
        for k,pos in enumerate(loc.split(4,dim=1)):
            v=V.L.scores(model,cfg,obs,data,ri,rs,at,t[at],pos,target,self.seed+step,
                         tuple(x[at] for x in inputs),tuple(x[at] for x in mem),cache,carry)
            visual.append(v)
            if k==0:
                events[3].record()
        events[4].record()
        v=torch.cat(visual,dim=1).float()
        self.labels[0].append((self.x[at].half().cpu(),reward.float().cpu(),loc.cpu(),v[...,1].cpu()))
        torch.testing.assert_close(paired.float(),v[:,:4,0],rtol=.001,atol=.002)
        events[-1].synchronize()
        delta=reward.gather(1,loc).float()-v[...,0]
        self.cost.append((len(at),*(events[i].elapsed_time(events[i+1]) for i in range(4)),
                          float((delta-delta.mean(1,keepdim=True)).square().mean().sqrt()),float(delta.abs().max())))


@torch.no_grad()
def collect(model,cfg,teacher,head):
    eps,starts,_=S.fresh_sites(cfg)
    rows,cost=[],[]
    for i in range(0,len(eps),6):
        ids=np.arange(i,min(i+6,len(eps)))
        ctrl=Tape(model,[head],[.8],122185+i,True)
        R.run_batch(model,cfg,teacher,{},eps,ids,starts[ids],np.full(len(ids),-1),64,
                    ("uniform",),None,False,tiles=True,policy_state=ctrl,score_predictions=False)
        rows.extend(ctrl.labels[0])
        cost.extend(ctrl.cost)
        print("collected",i+len(ids),len(eps),flush=True)
    torch.save(L.pack(rows),OUT/"new_tape.pt")
    (OUT/"teacher_time.json").write_text(json.dumps(cost,indent=2)+"\n")


def replay(head,fresh,archive,looks,learn_rate,clean_replay=.5):
    x,r,win,v=(z.to(DEV) for z in fresh)
    vi=10 if looks==10 else 4
    rx=x if looks==49 else x.gather(1,win[:,:looks,None].expand(-1,-1,x.shape[-1]))
    r=r if looks==49 else r.gather(1,win[:,:looks])
    vx=x.gather(1,win[:,:vi,None].expand(-1,-1,x.shape[-1]))
    fresh=(rx,vx,r,v[:,:vi])
    archive=[z.to(DEV) for z in archive]
    scale=head.scale
    def prep(tape):
        x1,x2,r,v=tape
        return ((x1.float()-head.mean)/head.std,(x2.float()-head.mean)/head.std,
                (r-r.mean(1,keepdim=True))/scale[0],(v-v.mean(1,keepdim=True))/scale[1])
    fresh,archive=prep(fresh),prep(archive)
    opt=torch.optim.AdamW(head.net.parameters(),lr=learn_rate,weight_decay=.05)
    rng=np.random.default_rng(122187)
    snapshots={}
    for step in range(1,209):
        loss=0
        for w,tape in ((1-clean_replay,fresh),(clean_replay,archive)):
            idx=rng.integers(len(tape[0]),size=16)
            for j in (0,1):
                z=head.net(tape[j][idx])[...,j]
                loss=loss+w*(z-z.mean(1,keepdim=True)-tape[j+2][idx]).square().mean()/2
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.net.parameters(),1,error_if_nonfinite=True)
        opt.step()
        if step in (4,16,52,208):
            snapshots[step]=copy.deepcopy(head.net.state_dict())
    return snapshots


def select(head,fresh):
    archive=S.broad(head)
    old,x,scale=T.load()
    labels=old["val"]
    val=x["val"]
    policy=lambda model:.8*D.F.policy(D.F.predictions(val,model.cpu(),head.mean.cpu(),head.std.cpu()),"joint",.125).numpy()+.2/49
    baseline=policy(head.net)
    head.net.to(DEV)
    natural=labels["rows"][:,2]>0
    event=labels["rows"][:,3]>0
    result={}
    for n,lr,weight in ((4,2e-4,.5),(10,2e-4,.5),(49,2e-4,.5),(49,5e-5,.5),(49,2e-4,.8)):
        new=copy.deepcopy(head)
        for step,state in replay(new,fresh,archive,n,lr,weight).items():
            new.net.load_state_dict(state)
            q=policy(new.net)
            new.net.to(DEV)
            gain=((q-baseline)[...,None]*labels["value"]).sum(1)
            scores=[float(gain[natural,1].mean()),float(gain[event,0].mean())]
            tag=f"{n}_{lr}_{weight}_{step}"
            result[tag]=scores
            torch.save(dict(head=state,mean=head.mean,std=head.std,scale=scale),OUT/f"live_{tag}.pt")
    (OUT/"live_val.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result,flush=True)


def main():
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    path=L.OUT/"head_49_49_120501.pt"
    base=L.load_head(path)
    base.scale=torch.load(path,map_location=DEV,weights_only=True)["scale"]
    if "collect" in ARGS:
        model,cfg,teacher=V.load_world("mature")
        collect(model,cfg,teacher,base)
    select(base,torch.load(OUT/"new_tape.pt",map_location="cpu",weights_only=True))


if __name__=="__main__":
    main()
