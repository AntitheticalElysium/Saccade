"""Assess display transitions against known step times in paired frozen-model continuations."""
import argparse
import json
from collections import Counter,defaultdict
from .bench import *
from . import interaction

def prepare(folder,reader):
    paths=sorted(folder.glob("site*.npz"))
    items=[dict(np.load(path)) for path in paths]
    frames=torch.from_numpy(np.concatenate([np.concatenate([item["factual"][:20],item["predicted"]]) for item in items]))
    offsets=np.r_[0,np.cumsum([20+len(item["predicted"]) for item in items])]
    raw=[r for part in frames.split(32) for r in reader.read(part)]
    for row in raw:
        row.pop("pellets",None)
    sup=T.PLAY.Supplement(reader,T.SUP/"hidden-reader.pt")
    evidence=T.TRACK.actor_choices(reader,frames)
    z,_=features(reader,frames,"cpu")
    gru=predict(load("dense_gru"),frames,offsets).numpy()
    risks={name:predict_pair(trainmodel(name),z,offsets) for name in ["track","robust","dense_track","dense_robust"]}
    site_data=[]
    for j,item in enumerate(items):
        a,b=offsets[j:j+2]
        h=torch.from_numpy(item["hidden"])
        evidence[a+20:b]=T.TRACK.actor_choices(reader,frames[a+20:b],sup,h)
        for t in range(a+20,b):
            raw[t]=sup.step(raw[t],h[t-a-20])
        site_data.append(dict(kind=str(item["kind"]),idx=int(item["index"]),t=int(item["t"]),p=frames[a:b],
                              rows=raw[a:b],evidence=evidence[a:b],h=[None]*19+list(h),terminal=bool(item["ended"]),
                              gru=gru[a:b],risks={key:v[a:b] for key,v in risks.items()},pair=z[a:b]))
    return site_data

def evaluate(data,reader,modes,risk):
    report={}
    for mode in modes:
        scores=defaultdict(Counter)
        for case in data:
            case["risk"]=case["risks"][risk]
            result=variant(mode,case,reader)
            q=scores[case["kind"]]
            phases=np.array([r["phase"] for r in result])
            died=(phases[1:]==2)&(phases[:-1]!=2)
            q.update(n=1,already=int(phases[19]==2),exact=int(died[19]),by2=int(died[19:22].any()),
                     by5=int(died[19:].any()),early=int(died[19:21].any()),ready=int(1 in phases[20:23]),
                     premature=int((phases[15:20]==2).any()))
            if died[19:22].any():
                t=np.where(died[19:22])[0][0]+20
                x=np.asarray([xy(r) for r in result[t-2:t+1]])
                q["near"]+=int(np.any(distance(x[:,:1],x[:,1:])<=13))
                q["sustained"]+=int(np.sum(phases[t:]==2)>=3)
        report[mode]=scores
        print(mode,[(k,c["n"],c["exact"],c["by2"],c["near"],c["sustained"],c["early"],c["premature"]) for k,c in scores.items()],flush=True)
    return report

@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--folder",default=".")
    parser.add_argument("--modes",nargs="+",default=["old","gru_skip","fused_skip","fused_direct_skip","fused_low_direct_skip"])
    parser.add_argument("--risk",default="track")
    args=parser.parse_args()
    torch.set_num_threads(2)
    folder=OUT/args.folder
    reader=T.PLAY.load_reader(T.READER)
    path=folder/"readings.pt"
    if path.exists():
        rows=torch.load(path,map_location="cpu",weights_only=False)
    else:
        assert len(list(folder.glob("site*.npz")))==len(json.loads((folder/"cases.json").read_text()))
        rows=prepare(folder,reader)
        torch.save(rows,path)
    report=evaluate(rows,reader,args.modes,args.risk)
    (OUT/f"{args.name}.json").write_text(json.dumps(report,indent=2))

if __name__=="__main__":
    main()
