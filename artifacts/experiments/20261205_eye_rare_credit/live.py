"""Matched own-history training with dense reward-only counterfactual scoring."""
import importlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

ARGS=sys.argv[1:]
V=importlib.import_module("artifacts.experiments.20261205_ap1_eye_validation.rollin")
B=V.D.B
D,R,DEV=V.D,V.R,V.DEV
OUT=Path(__file__).resolve().parent/"run"


def reward_scores(model,data,obs,record,rows,ts,carry,carry_rows=None):
    """All rewards need the actual sharp crop and Mamba, with no denoiser."""
    g=R.M
    centres=R.C.CENTRES.to(DEV)
    fix=centres.repeat(len(rows),1)
    n=len(centres)
    ri,ti=rows.repeat_interleave(n),ts.repeat_interleave(n)
    ci=(rows if carry_rows is None else carry_rows).repeat_interleave(n)
    p=obs.p[ri,ti]
    v=obs.v[ri,ti]
    values=[]
    # Keep the percept convolution and Mamba state bounded on the laptop.
    for i in range(0,len(ri),256):
        ix=slice(i,i+256)
        r,t,f=ri[ix],ti[ix],fix[ix]
        sharp=model.perception.sharp(g.crop(data["frames"][r,t],f))
        tok=model.belief.percept_embed(g.Percept(p[ix],sharp,v[ix],f),record[r,t])
        in_=model.belief.tokens(tok[:,None],*(data[k][r,t,None] for k in ("reward","terminated","action")))
        y,_=model.belief(in_,g.carry_rows(carry,ci[ix]))
        logp=model.outcome.reward_logp(model.outcome.features(y[:,1],None),data["reward"][r,t+1])
        values.append(logp)
    return torch.cat(values).reshape(len(rows),n)


def pack(rows):
    return tuple(torch.cat(x,0) for x in zip(*rows))


class DensePolicy(V.Policy):
    def __init__(self,*args,dense,anchor=False,**kw):
        super().__init__(*args,**kw)
        self.dense=dense
        self.anchor=anchor
        self.credit=[]
        self.timing=[]

    def prepare_feedback(self,data,obs,ri,rs):
        if not hasattr(self,"repeated"):
            a=len(self.heads)
            repeat=lambda q:q.repeat_interleave(a,0)
            self.repeated={k:repeat(data[k]) for k in ("frames","prev_action","reward","terminated","action")}
            self.obs=R.M.Percept(*(repeat(z) for z in obs.parts()),repeat(obs.fix))
            self.ri,self.rs=repeat(ri),repeat(rs)

    def feedback(self,model,cfg,data,obs,ri,rs,t,cache,carry,inputs,mem,step):
        n,a=len(t),len(self.heads)
        row=torch.arange(n,device=DEV)
        if self.anchor:
            if step!=24:
                return
            ids=torch.arange(n*a,device=DEV)
            vals=reward_scores(model,data,obs,rs,row.repeat_interleave(a),t.repeat_interleave(a),carry,ids)
            vals=vals.reshape(n,a,49)
            unbiased=[]
            with torch.autocast(DEV.type,enabled=False):
                for h in self.heads:
                    z=h.net((self.x.half().float()-h.mean)/h.std)
                    unbiased.append(.8*(z.sum(-1)/.125).softmax(-1).reshape(n,a,49)+.2/49)
            p=torch.stack(unbiased,dim=2)
            full=vals[:,:,None,:]
            self.credit.append(((p*full).sum(-1).float().cpu().numpy(),
                                (full.max(-1).values-full.min(-1).values).float().cpu().numpy()))
            return
        if not self.make_labels:
            return
        event=data["reward"][row,t+1]<R.RISK
        sites=row if step%8==3 else row[event]
        if step<2 or not len(sites):
            return
        self.prepare_feedback(data,obs,ri,rs)
        ids=(sites[:,None]*a+torch.arange(a,device=DEV)).flatten()
        at=t[sites].repeat_interleave(a)
        w=torch.as_tensor(np.stack([self.random.permutation(49)[:4] for _ in range(len(sites))]),device=DEV)
        pr=torch.as_tensor(self.random.integers(49,size=len(sites)),device=DEV)
        sparse=V.L.scores(model,cfg,self.obs,self.repeated,self.ri,self.rs,ids,at,w.repeat_interleave(a,0),
                          pr.repeat_interleave(a),self.seed+step,tuple(z[ids] for z in inputs),
                          tuple(z[ids] for z in mem),cache,carry)
        x=self.x[ids].reshape(len(sites),a,49,-1)
        sparse=sparse.reshape(len(sites),a,4,2)
        for arm in range(a):
            if self.dense[arm]:
                rew=reward_scores(model,self.repeated,self.obs,self.rs,ids[arm::a],at[arm::a],carry)
                rx=x[:,arm]
            else:
                rew=sparse[:,arm,:,0]
                rx=x[:,arm].gather(1,w[...,None].expand(-1,-1,x.shape[-1]))
            vx=x[:,arm].gather(1,w[...,None].expand(-1,-1,x.shape[-1]))
            self.labels[arm].append((rx.half().cpu(),vx.half().cpu(),rew.float().cpu(),sparse[:,arm,:,1].float().cpu()))


def fit(head,rows,steps):
    rx,vx,rew,vis=tuple(z.to(DEV).float() for z in rows)
    centre=lambda a:a-a.mean(1,keepdim=True)
    rx=(rx-head.mean)/head.std
    vx=(vx-head.mean)/head.std
    rew=centre(rew)/head.scale[0]
    vis=centre(vis)/head.scale[1]
    dense=rx.shape[1]!=vx.shape[1]
    for _ in range(steps):
        i=torch.randint(len(rx),(32,),device=DEV,generator=head.gen)
        rpred=head.net(rx[i])
        vpred=head.net(vx[i]) if dense else rpred
        loss=((centre(rpred[...,0])-rew[i]).square().mean()+(centre(vpred[...,1])-vis[i]).square().mean())/2
        head.opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.net.parameters(),1.0,error_if_nonfinite=True)
        head.opt.step()
    return float(loss.detach())


def warm(dense):
    t=np.load(B.OUT/"train.npz")
    x=np.load(D.OUT/"d8_empty_train.npy",mmap_mode="r")
    n=512
    rng=np.random.default_rng(120782)
    rows=rng.choice(len(t["rows"]),603,replace=False)
    w=np.stack([rng.permutation(49)[:4] for _ in rows])
    broad=x[rows,:,:n].copy()
    small=x[rows[:,None],w,:n].copy()
    y=t["value"][rows[:,None],w]
    h=V.Head(n)
    norm=torch.from_numpy(small).to(DEV).float()
    h.mean,h.std=norm.mean((0,1)),norm.std((0,1)).clamp_min(.02)
    ty=torch.from_numpy(y).to(DEV)
    h.scale=(ty-ty.mean(1,keepdim=True)).square().mean((0,1)).sqrt().clamp_min(.00001)
    out=(broad,small,t["value"][rows,:,0],y[:,:,1]) if dense else (small,small,y[:,:,0],y[:,:,1])
    return h,tuple(torch.from_numpy(v) for v in out)


@torch.no_grad()
def collect(model,cfg,teacher,eps,starts,heads,alpha,dense,seed):
    all_rows=[[] for _ in heads]
    for i in range(0,len(eps),6):
        ids=np.arange(i,min(i+6,len(eps)))
        ctrl=DensePolicy(model,heads,alpha,seed+i,True,dense=dense)
        R.run_batch(model,cfg,teacher,{},eps,ids,starts[ids],np.full(len(ids),-1),64,
                    ("uniform",)*len(heads),None,False,policy_state=ctrl,score_predictions=False)
        for into,new in zip(all_rows,ctrl.labels):
            into.extend(new)
    return [pack(x) for x in all_rows]


def load_head(ck):
    ck=torch.load(ck,map_location=DEV,weights_only=True)
    h=V.Head(len(ck["mean"]))
    h.net.load_state_dict(ck["head"])
    h.mean,h.std=ck["mean"],ck["std"]
    if "scale" in ck:
        h.scale=ck["scale"]
    return h


def panel(cfg):
    source=R.D.load_split(cfg)
    pool=source["final"]
    rng=np.random.default_rng(121583)
    chosen,anchors=[],[]
    for j in rng.permutation(len(pool)):
        ep=pool[j]
        rew=R.D.episode_fields(ep)["rewards"].numpy()
        ix=np.flatnonzero(rew[48:min(236,len(rew)-10)]<R.RISK)+48
        if len(ix) and ep.T>=246:
            chosen.append(ep)
            anchors.append(int(rng.choice(ix)))
        if len(chosen)==192:
            break
    assert len(chosen)>=128
    t=np.asarray(anchors)
    return chosen,t-24,t


@torch.no_grad()
def test(model,cfg,teacher,heads,names):
    eps,start,anchor=panel(cfg)
    pairs=[]
    audit=[]
    for i in range(0,len(eps),6):
        ids=np.arange(i,min(i+6,len(eps)))
        ctrl=DensePolicy(model,heads,[.8]*len(heads),121586+i,False,dense=(),anchor=True)
        z=R.run_batch(model,cfg,teacher,{},eps,ids,start[ids],anchor[ids],32,
                      ("uniform",)*len(heads),None,False,policy_state=ctrl,score_predictions=False)
        assert (z["reward"][:,24]<R.RISK).all()
        pairs.append(-z["reward_nll"][:,24])
        audit.extend(ctrl.credit)
        if (i+6)%48==0 or i+6>=len(eps):
            print("final held-out",min(len(eps),i+6),len(eps),flush=True)
    scores=np.concatenate(pairs)
    e,s=(np.concatenate(z,0) for z in zip(*audit))
    np.savez(OUT/"final_rows.npz",scores=scores,crossed=e,spans=s,names=names,anchors=anchor,
             sources=np.asarray([R.episode_id(ep) for ep in eps]))
    r=np.random.default_rng(121590).integers(len(eps),size=(4096,len(eps)))
    def mean(v):
        return [float(v.mean()),*np.quantile(v[r].mean(1),[.025,.975]).tolist()]
    ref=names.index("original")
    result={name:dict(achieved_vs_original=mean(scores[:,j]-scores[:,ref]),
                      own_expected_vs_original=mean(e[:,j,j]-e[:,ref,ref]),
                      same_original_history=mean(e[:,ref,j]-e[:,ref,ref]),
                      history_only=mean(e[:,j,ref]-e[:,ref,ref]),
                      own_policy_interaction=mean((e[:,j,j]-e[:,j,ref])-(e[:,ref,j]-e[:,ref,ref])))
            for j,name in enumerate(names)}
    (OUT/"final.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result),flush=True)


def main(test_only):
    torch.set_num_threads(2)
    model,cfg,teacher=V.load_world("mature")
    if test_only:
        paths=(B.OUT/"head_120501.pt",V.OUT/"balanced_candidate.pt",OUT/"head_49_4_120501.pt",
               OUT/"sparse_live.pt",OUT/"dense_live.pt")
        test(model,cfg,teacher,[load_head(q) for q in paths],
             ["original","old_regression","dense_static","sparse_live","dense_live"])
        return
    dense=(False,True)
    heads,warms=tuple(zip(*(warm(k) for k in dense)))
    for k,h,x in zip(dense,heads,warms):
        now=time.perf_counter()
        print("bootstrap",k,fit(h,x,700),time.perf_counter()-now,flush=True)
    pool=[e for e in R.D.load_split(cfg)["train"] if e.T>=256]
    ix=np.random.default_rng(120396).permutation(len(pool))
    for r in range(4):
        eps=[pool[i] for i in ix[160+24*r:184+24*r]]
        st=np.random.default_rng(120612+r).integers(24,140,len(eps))
        al=[.2*(r+1)]*len(heads)
        now=time.perf_counter()
        tape=collect(model,cfg,teacher,eps,st,heads,al,dense,120620+r)
        losses=[]
        for h,fresh,archive in zip(heads,tape,warms):
            n=len(fresh[0])
            keep=np.random.default_rng(120791+r).choice(len(archive[0]),n,replace=False)
            losses.append(fit(h,tuple(torch.cat((a,b[keep])) for a,b in zip(fresh,archive)),52))
        print("round",r,losses,time.perf_counter()-now,flush=True)
    for name,h in zip(("sparse_live","dense_live"),heads):
        torch.save(dict(head=h.net.state_dict(),mean=h.mean,std=h.std,scale=h.scale),OUT/f"{name}.pt")
    old=load_head(B.OUT/"head_120501.pt")
    failed=load_head(V.OUT/"balanced_candidate.pt")
    dense_static=load_head(OUT/"head_49_4_120501.pt")
    test(model,cfg,teacher,[old,failed,dense_static,*heads],
         ["original","old_regression","dense_static","sparse_live","dense_live"])


if __name__=="__main__":
    main("--test-only" in ARGS)
