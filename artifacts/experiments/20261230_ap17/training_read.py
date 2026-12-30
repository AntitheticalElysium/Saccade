"""Learning-curve and provenance measurements on AP1.7's own saved training records."""
from startup import *
from pathlib import Path
import world17 as W
import metrics17 as J
import senses
from functools import lru_cache
import sys

OUT=RUN/"pilot"
AP=ROOT/"artifacts/saccade_ap16_maze/p1_world1"


def open_checkpoint(p):
    return torch.load(p,map_location="cpu",weights_only=False,mmap=True)


@lru_cache(maxsize=1)
def corresponding():
    assert not GPU
    torch.manual_seed(1)
    old=M.M0(B.configuration())
    old=dict(old.named_parameters())
    new=dict(W.model(cfg17()).named_parameters())
    common=[n for n,p in old.items() if n in new and not n.startswith(("denoiser.place.","belief.recollection."))]
    baseline=[n for n in common if not torch.equal(old[n],new[n])]
    assert not baseline,baseline[:10]
    return dict(unchanged=len(common),parameters=sum(old[n].numel() for n in common))


def inspect_training():
    old=open_checkpoint(AP/"whole_01.pt")
    ck=open_checkpoint(OUT/"latest.pt")
    assert not ck["test"]
    steps=ck["k"]
    trace=list(map(json.loads,(OUT/"train.jsonl").read_text().splitlines()))
    assert len(trace)>=steps and all(i+1==row["step"] and (i+1)*1024==row["frames"] for i,row in enumerate(trace[:steps]))
    trace=trace[:steps]
    print("updates",steps,"eye",[(v["step"],v["eye"]) for v in trace if v["eye"]][-1:])
    summary=dict(common=corresponding(),update=steps,world_visits=ck["walks"]["uid"],
                 config=ck["cfg"]["ap17"],pilot_source=ck["prov"]["git_commit"],
                 peak_gib=max(v["gpu_gib"] for v in trace),peak_host_gib=max(v["rss_gib"] for v in trace),
                 seconds_updates=sum(v["seconds"] for v in trace))
    eye=ck["eye"]
    summary["eye"]={k:eye[k] for k in ("labels","steps","version","ready")}
    if steps==2500:
        assert ck["walks"]==old["streams"] and old["fixation_controller"]["served_version"]==0
        assert eye["ready"] and len(eye["buffer"])==1
        summary["same_stream_state_as_parent"]=True
        summary["eye"]["anchor"]=len(eye["buffer"][0][0])
        summary["eye"]["labels_by_crop"]=summary["eye"]["anchor"]*49+(eye["labels"]-summary["eye"]["anchor"])*4
        summary["same_training_manifest"]=ck["prov"]["manifest_sha256"]==old["provenance"]["manifest_sha256"]
        assert summary["same_training_manifest"]
        summary["checkpoints"]={p.name:digest(p) for p in sorted((OUT).glob("step*.pt"))}
        summary["reference_checkpoint"]=digest(AP/"ckpt_01.pt")
    intervals=[]
    prior=list(map(json.loads,(AP/"log.jsonl").read_text().splitlines()))
    for stop in sorted(set(x for x in [250,500,750,1000,1250,1500,1750,1875,2000,2250,2500,steps] if 0<x<=steps)):
        ours=[v for v in trace if stop-249<=v["step"]<=stop and v["step"]%25==0]
        theirs=[v for v in prior if stop-249<=v["update"]<=stop and v["update"]%25==0 and "g1" in v]
        if not ours or len(ours)!=len(theirs):
            continue
        assert [v["step"] for v in ours]==[v["update"] for v in theirs]
        both={}
        for key in ("g1","tsp","rec","reward_forecast_1","distance","movement","reward","cont"):
            both[key]=[float(np.mean([v[key] for v in part])) for part in (ours,theirs)]
        intervals.append(dict(stop=stop,both=both,
                              nll=[float(np.mean([v[q] for v in ours])) for q in ("spatial_before","spatial_after")],
                              grads=np.mean([v["grad"] for v in ours],axis=0)))
    summary["intervals"]=intervals
    # This is a sample from the active training walk, never a DEV result.
    live=ck["live"]
    f=E_model().denoiser.place.fields
    word=live.book.moments(f)
    present=live.book.world.cpu().numpy()
    addresses=word["where"].float().numpy()
    truth=ck["labels"].float().numpy()
    truth=np.concatenate([truth[:,:,:2],np.cos(truth[:,:,2:]),np.sin(truth[:,:,2:])],2)
    on=present==present.max(1,keepdims=True)
    heads=J.errors(addresses[on].astype(float),truth[on])
    sample={k:float(np.mean(v)) for k,v in heads.items()}
    print("currently in book, in sample",int(on.sum()),sample)
    print("last interval",intervals[-1] if intervals else None)
    if steps==2500:
        save("training",summary)
        # Compact history, no raw images, trajectories, agent weights, or absolute positions.
        cols=["step","lr","gn","g1","tsp","rec","movement","distance","reward","reward_forecast_1",
              "spatial_before","spatial_after","seconds","gpu_gib"]
        rows=np.array([[v[k] for k in cols] for v in trace])
        np.savetxt(HERE/"trajectory.csv",rows,delimiter=",",fmt="%.9g",comments="",header=",".join(cols))


@lru_cache(maxsize=1)
def E_model():
    return W.model(cfg17())


if __name__=="__main__":
    inspect_training()
