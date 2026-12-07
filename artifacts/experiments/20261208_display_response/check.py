from .phase import *
from importlib import import_module
from collections import defaultdict

def load(name):
    state=torch.load(OUT/f"{name}.pt",weights_only=True)
    model=PhaseNet(state["kind"])
    model.load_state_dict(state["weights"])
    return model.eval()

@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    reader=T.PLAY.load_reader(T.READER)
    models={name:load(name) for name in ("frame","balanced","delta","gru")}
    sites=[dict(np.load(path)) for path in sorted(OUT.glob("site*.npz"))]
    print("n",len(sites),flush=True)
    widths=[len(s["predicted"]) for s in sites]
    data=torch.from_numpy(np.concatenate([np.concatenate([s["factual"][:20],s["predicted"]]) for s in sites]))
    starts=np.r_[0,np.cumsum(np.array(widths)+20)]
    def test(x,offsets):
        raw=torch.cat([reader.heads.status(part.float().flatten(1))[:,:6].softmax(-1) for part in x.split(128)])
        return {"old":raw,**{k:predict(m,x,offsets) for k,m in models.items()}}
    scores_by_site={}
    for key,pr in test(data,starts).items():
        report=defaultdict(list)
        for a,b,site in zip(starts,starts[1:],sites):
            t=pr[a+20:b].numpy(); true=site["phase"][20]
            report[str(site["kind"])].append((int(t[0].argmax()==2),int((t[:3].argmax(-1)==2).any()),int(t[0].argmax()==true),
                                                 float(t[0,2]),float(t[:,2].mean())))
        scores_by_site[key]={k:np.round(np.mean(v,axis=0),4).tolist() for k,v in report.items()}
        print("sampled",key,scores_by_site[key],flush=True)
    print("long runs",flush=True)
    x=torch.from_numpy(np.concatenate([np.load(T.OUT/f"tape{k}.npz")["p"] for k in range(10)]))
    offsets=np.r_[0,np.cumsum([len(np.load(T.OUT/f"tape{k}.npz")["p"]) for k in range(10)])]
    for key,pr in test(x,offsets).items():
        y=pr.argmax(-1).numpy()
        print(key,np.bincount(y,minlength=6).tolist(),np.sum((y[1:]==2)&(y[:-1]==0)),flush=True)
    (OUT/"site_report.json").write_text(json.dumps(scores_by_site,indent=2))
    x,y,offsets=archive("dev")
    report={}
    for key,pr in test(x,offsets).items():
        report[key]=scores(y.numpy(),offsets,pr.argmax(-1).numpy())
        print("real",key,report[key],flush=True)
    (OUT/"real_report.json").write_text(json.dumps(report,indent=2))

if __name__=="__main__":
    main()
