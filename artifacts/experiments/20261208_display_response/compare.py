"""Pair the current presentation with candidate readouts on held-out episodes."""
from .native import *
from . import timing
import argparse


def event_models(name="events"):
    result=[]
    for weights in torch.load(OUT/f"{name}.pt",weights_only=True):
        model=EventNet()
        model.load_state_dict(weights)
        result.append(model.eval())
    return result


@torch.inference_mode()
def score(data,reader,phase_net,heads,tracks):
    p=data["p"].float()
    n=len(p)
    g=phase.predict(phase_net,p,[0,n])
    data["gru"]=g.numpy()
    event=[None]*n
    onset=[None]*n
    precise=[None]*n
    if data["h"] is not None:
        old=reader.heads.status(p.flatten(1))[:,:6].softmax(-1)
        pos=[i+1 for i,h in enumerate(data["h"]) if h is not None]
        h=phase_head(reader)(torch.stack([data["h"][i-1] for i in pos])).softmax(-1)
        hidden=torch.zeros(n,3)
        hidden[pos]=h
        raw=data["pair"]
        hazard=torch.from_numpy(np.stack([predict_pair(m,raw,[0,n]) for m in tracks],axis=1))
        x=event_features(g,old,hidden,hazard)
        q,s=[torch.stack([head(x).sigmoid() for head in group]).mean(0) for group in heads[:2]]
        local=torch.cat([x,timing.recent(raw)],dim=-1)
        correct=torch.stack([model(local).sigmoid() for model in heads[2]]).mean(0)
        for t in pos:
            event[t]=float(q[t])
            onset[t]=float(s[t])
            precise[t]=float(correct[t])
    data["event"]=event
    data["onset"]=onset
    data["precise"]=precise


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--modes",nargs="+",default=["old","learned_quick","learned_skip","learned_delay_quick","learned_strict_quick"])
    parser.add_argument("--holdout",action="store_true")
    args=parser.parse_args()
    torch.set_num_threads(2)
    reader=T.PLAY.load_reader(T.READER)
    nets=(load("dense_gru"),[event_models(),event_models("onset"),timing.networks()],[trainmodel(n) for n in ("track","robust","dense_track","dense_robust")])
    root=OUT/"holdout" if args.holdout else OUT
    sites=torch.load(root/"readings.pt",map_location="cpu",weights_only=False)
    for j,s in enumerate(sites):
        z=np.load(root/f"site{j:03d}.npz")
        s["p"]=torch.from_numpy(np.concatenate([z["factual"][:20],z["predicted"]]))
        score(s,reader,*nets)
    report=evaluate(sites,reader,args.modes,"track")
    (OUT/f"{args.name}_events.json").write_text(json.dumps(report,indent=2))
    del sites
    result={}
    for label in ("real","dream"):
        result[label]={}
        totals={m:Counter() for m in args.modes}
        for k in (range(6,10) if args.holdout else range(6)):
            data=torch.load(OUT/f"{label}{k}.pt",map_location="cpu",weights_only=False)
            if label=="dream":
                data["pair"]=torch.load(OUT/f"long{k}.pt",weights_only=True)["pair"]
            score(data,reader,*nets)
            summary={}
            for m in args.modes:
                output=variant(m,data,reader)
                summary[m]=tracks(output,None,data["truth"] if label=="real" else None,data["phase"])
                totals[m].update(summary[m])
            result[label][k]=summary
        print(label,totals,flush=True)
        (OUT/f"{args.name}.json").write_text(json.dumps(result,indent=2))

if __name__=="__main__":
    main()
