"""Fit an event confidence readout with sampled input and recorded transition labels."""
from .events import *
from . import check
from . import phase
from torch import nn

class EventNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers=nn.Sequential(nn.Linear(14,24),nn.SiLU(),nn.Linear(24,1))

    def forward(self,x):
        return self.layers(x).squeeze(-1)


def event_features(phase_prob,raw_prob,hidden_prob,tracks):
    # Four interaction estimates, with the most recent one and their short causal maxima.
    peaks=torch.nn.functional.max_pool1d(torch.nn.functional.pad(tracks.T[None],(5,0)),6,stride=1)[0].T
    return torch.cat((phase_prob[:,1:3],raw_prob[:,1:3],hidden_prob[:,1:3],tracks,peaks),dim=-1)


def phase_head(reader):
    return OLD.LIFE.Lifecycle(True,T.SUP/"phase-reader.pt",reader).hidden

@torch.inference_mode()
def collect(folder,reader):
    paths=sorted(folder.glob("site*.npz"))
    sites=[dict(np.load(path)) for path in paths]
    frames=torch.from_numpy(np.concatenate([np.concatenate([s["factual"][:20],s["predicted"]]) for s in sites]))
    offsets=np.r_[0,np.cumsum([20+len(s["predicted"]) for s in sites])]
    ids=np.concatenate([np.arange(a+20,b) for a,b in zip(offsets[:-1],offsets[1:])])
    z,_=features(reader,frames,"cpu")
    gru=torch.from_numpy(predict(load("dense_gru"),frames,offsets).numpy())
    old=reader.heads.status(frames.flatten(1))[:,:6].softmax(-1)
    h=torch.from_numpy(np.concatenate([s["hidden"] for s in sites]))
    latent=torch.zeros(len(frames),3)
    latent[ids]=phase_head(reader)(h).softmax(-1)
    hazards=torch.from_numpy(np.stack([predict_pair(trainmodel(name),z,offsets) for name in
                                      ("track","robust","dense_track","dense_robust")],axis=1))
    X=event_features(gru,old,latent,hazards)[ids]
    targets=torch.tensor(np.concatenate([s["phase"][20:20+len(s["predicted"])] for s in sites])).long()
    target=targets==2
    event=np.asarray([str(s["kind"]) for s in sites])
    torch.save(dict(x=X, label=target, offsets=torch.tensor(np.r_[0,np.cumsum(np.diff(offsets)-20)]), kind=event.tolist()),
               folder/"event_inputs.pt")
    return X,target,np.r_[0,np.cumsum(np.diff(offsets)-20)],event


def fit(x,y,seed):
    torch.manual_seed(seed)
    model=EventNet()
    opt=torch.optim.AdamW(model.parameters(),lr=.004,weight_decay=.05)
    for _ in range(550):
        ix=torch.randint(len(x),(96,))
        pred=model(x[ix])
        loss=nn.functional.binary_cross_entropy_with_logits(pred,y[ix].float())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return model.eval()


@torch.inference_mode()
def summarize(models,items):
    x,y,offsets,kind=items
    p=torch.stack([m(x).sigmoid() for m in models]).mean(0).numpy()
    report={}
    for name in np.unique(kind):
        group=[p[a:b] for a,b,k in zip(offsets[:-1],offsets[1:],kind) if k==name]
        report[str(name)]={str(c):[sum(int(q[0]>=c) for q in group),sum(int(np.max(q[:3])>=c) for q in group),
                                   sum(int((q>=c).sum()>=3) for q in group)] for c in (.4,.6,.8,.9)}
    return report


def main():
    torch.set_num_threads(2)
    reader=T.PLAY.load_reader(T.READER)
    items={}
    for label,folder in (("pilot",OUT),("train",OUT/"train"),("holdout",OUT/"holdout")):
        print(label,flush=True)
        assert len(list(folder.glob("site*.npz")))==len(json.loads((folder/"cases.json").read_text()))
        items[label]=collect(folder,reader)
        print(len(items[label][0]),flush=True)
        if label=="train":
            models=[fit(*items[label][:2],s) for s in (1034,2048,4095)]
            torch.save([m.state_dict() for m in models],OUT/"events.pt")
            x,y,offsets,_=items[label]
            first=offsets[:-1]
            onset=[fit(x[first],y[first],s) for s in (1034,2048,4095)]
            torch.save([m.state_dict() for m in onset],OUT/"onset.pt")
            print("pilot",summarize(models,items["pilot"]),flush=True)
    report={k:summarize(models,v) for k,v in items.items()}
    (OUT/"native_report.json").write_text(json.dumps(report,indent=2))
    print(report,flush=True)


if __name__=="__main__":
    main()
