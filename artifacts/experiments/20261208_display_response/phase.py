"""Compare frame, delta and causal recurrent readers using the frozen encoder archive."""
import json
import numpy as np
import torch
from torch import nn
from saccade import data as D
from .samples import T, OUT

WINDOW=8

class PhaseNet(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.kind=kind
        self.register_buffer("scale",torch.ones(16))
        self.image=nn.Sequential(nn.Linear(1296,64),nn.GELU())
        size=64 if kind=="frame" else 64+81
        self.mix=nn.GRU(size,48,batch_first=True) if kind=="gru" else nn.Sequential(nn.Linear(size,48),nn.GELU())
        self.head=nn.Linear(48,6)

    def forward(self,x):
        z=x.float()/self.scale
        emb=self.image(z.flatten(-2))
        if self.kind!="frame":
            delta=(z[:,1:]-z[:,:-1]).square().mean(-1)
            change=torch.log1p(1000*delta).sort(-1).values
            emb=torch.cat([emb[:,1:],change],-1)
        if self.kind=="gru":
            return self.head(self.mix(emb)[0][:,-1])
        return self.head(self.mix(emb[:,-1]))


def archive(name):
    z=np.load(T.READER.parent/f"tokens_{name}.npz")
    offsets=z["offsets"]
    eps=D.load_split({"data":{"corpus":"artifacts/pacman_v2","monitor_fraction":.05}})[name][:len(offsets)-1]
    np.testing.assert_array_equal(offsets,D.frame_offsets(eps))
    target=np.concatenate([np.asarray(D.episode_fields(e)["game_state"]) for e in eps])
    return torch.from_numpy(z["P"]),torch.tensor(target).long(),offsets


def indices(offsets,window=WINDOW):
    return torch.cat([torch.arange(a+window-1,b) for a,b in zip(offsets[:-1],offsets[1:])])


def fit(kind,x,y,offsets,balanced):
    torch.manual_seed(20413)
    model=PhaseNet(kind)
    model.scale.copy_(x[:offsets[-1]:8].float().flatten(0,1).std(0).clamp_min(1e-4))
    idx=indices(offsets)
    transition=idx[y[idx]!=y[idx-1]]
    rare=idx[y[idx]!=0]
    print(kind,balanced,len(idx),len(transition),torch.bincount(y[idx]).tolist(),flush=True)
    opt=torch.optim.AdamW(model.parameters(),lr=.002)
    def pick(rows,n):
        return rows[torch.randint(len(rows),(n,))]
    for step in range(1200):
        ids=pick(idx,64)
        if balanced:
            ids[:12]=pick(transition,12)
            ids[12:24]=pick(rare,12)
        if step==900:
            opt.param_groups[0]["lr"]=.0004
        seq=x[ids[:,None]+torch.arange(1-WINDOW,1)]
        loss=nn.functional.cross_entropy(model(seq),y[ids])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),2.)
        opt.step()
    return model.eval()


@torch.inference_mode()
def predict(model,x,offsets):
    out=[]
    for a,b in zip(offsets[:-1],offsets[1:]):
        for batch in torch.arange(a,b).split(256):
            seq=x[(batch[:,None]+torch.arange(1-WINDOW,1)).clamp_min(int(a))]
            out.append(model(seq).softmax(-1))
    return torch.cat(out)


def scores(y,offsets,pr):
    acc=int((pr==y).sum())
    starts,ready,matched,ready_hits,false,freeze,actual_hits=0,0,0,0,0,0,0
    for a,b in zip(offsets[:-1],offsets[1:]):
        true=y[a:b]; pred=pr[a:b]
        at=np.where((true[1:]==2)&(true[:-1]==0))[0]+1
        res=np.where((true[1:]==1)&(true[:-1]==2))[0]+1
        got=np.where((pred[1:]==2)&(pred[:-1]!=2))[0]+1
        starts+=len(at); ready+=len(res)
        matched+=sum(int(np.any(abs(got-i)<=2)) for i in at)
        actual_hits+=sum(int(pred[i]==2) for i in at)
        ready_hits+=sum(int(np.any(pred[i:i+3]==1)) for i in res)
        false+=sum(int(np.all(abs(at-i)>2)) for i in got if true[i]==0)
        freeze+=int(np.sum((true==0)&(pred==2)))
    return dict(frames=len(y),correct=acc,onsets=starts,within2=matched,exact=actual_hits,
                false_starts=false,active_as_death=freeze,ready=ready,ready_hits=ready_hits)


def main():
    torch.set_num_threads(2)
    x,y,offsets=archive("train")
    reader=T.PLAY.load_reader(T.READER)
    results={}
    with torch.inference_mode():
        old=torch.cat([reader.heads.status(z.float().flatten(1))[:,:6] for z in x.split(256)]).argmax(-1)
    split=offsets[-17]
    results["old"]=scores(y[split:].numpy(),offsets[-17:]-split,old[split:].numpy())
    print("old",results["old"],flush=True)
    for name,kind,balanced in [("frame","frame",False),("balanced","frame",True),("delta","delta",True),("gru","gru",True)]:
        model=fit(kind,x,y,offsets[:-16],balanced)
        torch.save(dict(kind=kind,weights=model.state_dict(),world_sha256=reader.world_sha256),OUT/f"{name}.pt")
        pred=predict(model,x[split:],offsets[-17:]-split)
        results[name]=scores(y[split:].numpy(),offsets[-17:]-split,pred.argmax(-1).numpy())
        print(name,results[name],flush=True)
        (OUT/"validation.json").write_text(json.dumps(results,indent=2)+"\n")

if __name__=="__main__":
    main()
