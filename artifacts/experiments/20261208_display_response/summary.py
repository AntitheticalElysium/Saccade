"""Paired control, visibility and timing metrics on long playback."""
from .confirm import *
from .bench import distance
import numpy as np


def compare(left,right,truth,phase,commands):
    both=np.array([a["phase"]==0 and b["phase"]==0 for a,b in zip(left,right,strict=True)])
    stats={}
    for name,rows in (("old",left),("new",right)):
        pos=np.stack(list(map(xy,rows)))
        seen=np.isfinite(pos[...,0])
        length=distance(pos[1:],pos[:-1])
        continued=both[:-1]&both[1:]
        metrics=Counter(same_active=int(both.sum()),missing_player=int((both&~seen[:,0]).sum()),
                        missing_ghost=int((both[:,None]&~seen[:,1:]).sum()),
                        moved=int(((length[:,0]>1.5)&continued).sum()),
                        switches=int(((seen[1:,1:]!=seen[:-1,1:])&continued[:,None]).sum()),
                        fast=int(((length[:,1:]>10)&continued[:,None]).sum()))
        if truth is not None:
            motion=np.diff(truth[:,0],axis=0)
            norm=np.linalg.norm(motion,axis=-1)
            desired=np.array([(0,0),(0,-1),(-1,0),(0,1),(1,0)])[commands]
            def agrees(x):
                size=np.linalg.norm(x,axis=-1)
                return (size>1.5)&(size<16)&((x*desired).sum(-1)>=.85*size)
            previous=np.vstack([np.zeros(2),motion[:-1]])
            exact=agrees(motion)&~agrees(previous)&(np.linalg.norm(previous,axis=-1)>1.5)&(phase[1:]==0)&(phase[:-1]==0)
            generated=np.diff(pos[:,0],axis=0)
            active=np.array([r["phase"]==0 for r in rows])
            correct=agrees(generated)&active[1:]&active[:-1]
            metrics.update(turns=int(exact.sum()),turn_ok=int((exact&correct).sum()))
        stats[name]=dict(metrics)
    return stats


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    reader=T.PLAY.load_reader(T.READER)
    nets=models()
    report={}
    for label in ("real","dream"):
        report[label]={}
        for k in range(10):
            data=torch.load(OUT/f"{label}{k}.pt",map_location="cpu",weights_only=False)
            if label=="dream":
                data["pair"]=torch.load(OUT/f"long{k}.pt",weights_only=True)["pair"]
            score(data,reader,*nets)
            truth=data["truth"] if label=="real" else None
            old=variant("old",data,reader)
            new=variant(MODE,data,reader)
            report[label][k]=dict(old=tracks(old,None,truth,data["phase"]),new=tracks(new,None,truth,data["phase"]),
                                  common=compare(old,new,truth,data["phase"],data["keys"]))
            print(label,k,flush=True)
            (OUT/"long_results.json").write_text(json.dumps(report,indent=2))
    for name,groups in report.items():
        for k in ("old","new"):
            print(name,k,sum((Counter(g[k]) for g in groups.values()),Counter()),flush=True)
            print("shared",sum((Counter(g["common"][k]) for g in groups.values()),Counter()),flush=True)

if __name__=="__main__":
    main()
