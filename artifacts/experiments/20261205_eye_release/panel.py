"""Broaden reward teaching and check a locked gaze head on its own histories."""
import json

import numpy as np
import torch

from .fit import D,L,OUT,R,V


def prior_ids(keys):
    blocked=set()
    for folder in keys:
        for p in folder.glob("*.npz"):
            with np.load(p,allow_pickle=False) as z:
                for name in ("sources","source"):
                    if name in z and z[name].ndim==2 and z[name].shape[1]==2:
                        blocked.update(map(tuple,z[name]))
    return blocked


def pool(cfg,train,extra=(),max_anchor=250):
    d=R.D.load_split(cfg)
    if train:
        excluded=prior_ids((L.B.OUT,))
        # Earlier live studies used the front portion of this shuffled TRAIN list.
        ep=[e for e in d["train"] if e.T>=256]
        order=np.random.default_rng(120396).permutation(len(ep))
        eps=[ep[i] for i in order[650:] if R.episode_id(ep[i]) not in excluded]
    else:
        base=OUT.parents[1]
        dirs=(L.B.OUT,L.OUT,V.OUT,R.OUT,
              base/"20261205_eye_budget/run",base/"20261205_ap1_canonical_preflight/run")
        excluded=prior_ids(dirs+tuple(extra))
        eps=[e for k in ("final","dev","monitor") for e in d[k] if R.episode_id(e) not in excluded]
    rng=np.random.default_rng(122435 if train else 122436)
    eps=[eps[i] for i in rng.permutation(len(eps))]
    event,natural=[],[]
    for ep in eps:
        t=R.D.episode_fields(ep)["rewards"].numpy()
        q=np.flatnonzero(t[40:min(len(t)-8,max_anchor)]<R.RISK)+40
        if len(q) and len(event)<(224 if train else 192):
            anchor=int(rng.choice(q))
            event.append((ep,anchor-24))
        elif ep.T>100:
            if len(natural)<(112 if train else 96):
                natural.append((ep,int(rng.integers(24,min(120,ep.T-65)))))
    assert len(event)>=(200 if train else 120) and len(natural)>=80,(len(event),len(natural))
    return event,natural


class Recorder(V.Policy):
    def __init__(self,*a):
        super().__init__(*a)
        self.records=[]

    def feedback(self,model,cfg,data,obs,ri,rs,t,cache,carry,inputs,mem,step):
        if step==24:
            rows=torch.arange(len(t),device=L.DEV)
            y=L.reward_scores(model,data,obs,rs,rows,t,carry)
            rare=data["reward"][rows,t+1]<R.RISK
            self.records.append((self.x.half().cpu(),y.float().cpu(),rare.cpu()))


@torch.no_grad()
def collect():
    model,cfg,teacher=V.load_world("mature")
    ref=L.load_head(L.B.OUT/"head_120501.pt")
    event,natural=pool(cfg,True)
    tape=event+natural
    ep,starts=zip(*tape)
    starts=np.asarray(starts)
    result=[]
    for i in range(0,len(ep),6):
        j=np.arange(i,min(i+6,len(ep)))
        p=Recorder(model,[ref],[.8],122438+i,False)
        R.run_batch(model,cfg,teacher,{},ep,j,starts[j],np.full(len(j),-1),26,("uniform",),None,False,
                    tiles=True,policy_state=p,score_predictions=False)
        result.extend(p.records)
        if i%24==0:
            print("labelled",i+len(j),len(ep),flush=True)
    rows=L.pack(result)
    assert rows[-1][:len(event)].all()
    torch.save(rows,OUT/"dense_reward.pt")
    print("training diversity",len(rows[0]),int(rows[-1].sum()),flush=True)


def stats(d,seed):
    ix=np.random.default_rng(seed).integers(len(d),size=(4096,len(d)))
    return [float(d.mean()),*np.quantile(np.mean(d[ix],1),[.025,.975]).tolist()]


def batches(ep,starts,length):
    chunk=[]
    for i in np.argsort(starts,kind="stable"):
        if chunk and (len(chunk)==6 or starts[i]+length>min(ep[j].T for j in chunk)):
            yield np.asarray(chunk)
            chunk=[]
        assert starts[i]+length<=ep[i].T
        chunk.append(i)
    if chunk:
        yield np.asarray(chunk)


@torch.no_grad()
def evaluate():
    model,cfg,teacher=V.load_world("mature")
    ref=L.load_head(L.B.OUT/"head_120501.pt")
    revised=L.load_head(OUT/"candidate.pt")
    event,natural=pool(cfg,False)
    output={}
    for tag,group in (("natural",natural),("rare",event)):
        ep,starts=zip(*group)
        st=np.asarray(starts)
        length=26 if tag=="rare" else 64
        arrays=np.empty((len(ep),4 if tag=="rare" else 1),dtype=np.float32)
        done=0
        for j in batches(ep,st,length):
            i=int(j[0])
            if tag=="rare":
                policy=L.DensePolicy(model,[ref,revised],[.8]*2,122441+i,False,dense=(),anchor=True)
            else:
                policy=V.Policy(model,[ref,revised],[.8]*2,122441+i,False)
            z=R.run_batch(model,cfg,teacher,{},ep,j,st[j],np.full(len(j),-1),length,
                          ("uniform","uniform"),None,False,tiles=True,policy_state=policy,score_predictions=tag=="natural")
            if tag=="rare":
                assert (z["reward"][:,24]<R.RISK).all()
                q=policy.credit[0][0]
                arrays[j]=np.stack((q[:,1,1]-q[:,0,0],q[:,0,1]-q[:,0,0],q[:,1,0]-q[:,0,0],
                                    -z["reward_nll"][:,24,1]+z["reward_nll"][:,24,0]),1)
            else:
                q=z["visual"][:,:,1]-z["visual"][:,:,0]
                arrays[j]=np.nanmean(q.reshape(len(j),-1),axis=1)[:,None]
            if (done+len(j))//24!=done//24:
                print(tag,done+len(j),len(ep),flush=True)
            done+=len(j)
        assert done==len(ep) and np.isfinite(arrays).all()
        mat=arrays
        output[tag]=dict(n=len(mat),metrics=[stats(d,122442+k) for k,d in enumerate(mat.T)])
        (OUT/"guard.json").write_text(json.dumps(output,indent=2)+"\n")
        np.savez(OUT/f"guard_{tag}_rows.npz",changes=mat,sources=np.asarray([R.episode_id(e) for e in ep]))
        print(tag,output[tag],flush=True)


if __name__=="__main__":
    import os

    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    if os.environ.get("SACCADE_RELEASE_EVAL"):
        evaluate()
    else:
        collect()
