from .phase import *
from .features import features

class Interaction(nn.Module):
    """Shared local classifier per pair followed by pooling across identities."""
    def __init__(self,history):
        super().__init__()
        self.history=history
        self.body=nn.Sequential(nn.Linear(history*8,64),nn.GELU(),nn.Linear(64,32),nn.GELU(),nn.Linear(32,1))

    def forward(self,z):
        x=z[:,-self.history:].transpose(1,2).flatten(2)
        return self.body(x).squeeze(-1).amax(-1)


def load(name):
    return torch.load(OUT/f"relative_{name}.pt",weights_only=True)


def train(data,history,drop):
    torch.manual_seed(7840)
    model=Interaction(history)
    opt=torch.optim.AdamW(model.parameters(),lr=.003)
    y=data["phase"]; pair=data["pair"]
    ids=indices(data["offsets"][:-16].numpy())
    a=ids[(y[ids]==2)&(y[ids-1]==0)]
    positives=torch.cat([a,a+1])
    regular=ids[(y[ids]!=2)&(y[ids-1]==0)]
    negatives=regular[(pair[regular-1,:,2].amin(1)<3.6)]
    def pick(pool,n):
        return pool[torch.randint(len(pool),(n,))]
    print("cohorts",len(positives),len(negatives),len(regular),flush=True)
    for step in range(1600):
        ids=torch.cat([pick(positives,32),pick(regular,64),pick(negatives,32)])
        z=pair[ids[:,None]+torch.arange(1-history,1)]
        if drop:
            mask=torch.rand(len(z))<.4
            z[mask,-1]=z[mask,-2]
            z+=torch.randn_like(z)*.03
        if step==1200: opt.param_groups[0]["lr"]=.0005
        loss=nn.functional.binary_cross_entropy_with_logits(model(z),(y[ids]==2).float())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return model.eval()


@torch.inference_mode()
def predict_pair(model,pair,offsets):
    return torch.cat([model(pair[(ix[:,None]+torch.arange(1-model.history,1)).clamp_min(int(a))]).sigmoid()
                      for a,b in zip(offsets[:-1],offsets[1:]) for ix in torch.arange(a,b).split(1024)]).numpy()


def metrics(q,y,offsets,cut):
    result=dict(death=0,hit=0,exact=0,early=0,wrong=0,active=0)
    for a,b in zip(offsets[:-1],offsets[1:]):
        z=y[a:b]; p=q[a:b]
        starts=np.where((z[1:]==2)&(z[:-1]==0))[0]+1
        result["death"]+=len(starts)
        result["hit"]+=sum(int(np.max(p[t:t+3])>=cut) for t in starts)
        result["exact"]+=int((p[starts]>=cut).sum())
        result["early"]+=int((p[starts[starts>=2]-2]>=cut).sum())
        result["wrong"]+=int(((z==0)&(p>=cut)).sum())
        result["active"]+=int((z==0).sum())
    return result


def main():
    torch.set_num_threads(2)
    trainset=load("train")
    test=load("dev")
    results={}
    for name,history,drop in (("pair",1,False),("track",6,False),("robust",6,True)):
        model=train(trainset,history,drop)
        torch.save(dict(history=history,weights=model.state_dict()),OUT/f"{name}.pt")
        report={}
        for label,source in (("cal",trainset),("dev",test)):
            offsets=source["offsets"].numpy()
            if label=="cal": offsets=offsets[-17:]
            a=offsets[0]
            q=predict_pair(model,source["pair"][a:],offsets-a)
            report[label]={str(t):metrics(q,source["phase"][a:].numpy(),offsets-a,t)
                           for t in (.3,.5,.7,.85,.95,.99)}
        vals={}
        for path in sorted(OUT.glob("site*.npz")):
            site=np.load(path)
            z=torch.load(path.with_suffix(".pt"),weights_only=True)["pair"]
            q=predict_pair(model,z,[0,len(z)])[20:]
            vals.setdefault(str(site["kind"]),[]).append([float(q[0]),float(max(q[:3]))])
        report["sites"]={k:{str(t):(np.array(v)>=t).sum(0).tolist() for t in (.3,.5,.7,.85,.95,.99)} for k,v in vals.items()}
        results[name]=report
        print(name,report["dev"]["0.7"],report["sites"],flush=True)
        (OUT/"interaction.json").write_text(json.dumps(results,indent=2))

if __name__=="__main__":
    main()
