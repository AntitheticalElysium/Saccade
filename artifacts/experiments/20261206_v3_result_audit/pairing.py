"""Read the paired sealed trajectories and measure the factual readout floor."""
import importlib
import json
from pathlib import Path
import zlib

import numpy as np
import torch

from artifacts.pacman_display.world import load_world
from saccade.train import file_sha256

A=Path(__file__).resolve().parent
ROOT=A.parent
P=ROOT/"20261205_pacman_v3_data"
PANEL=P/"run"/"sealed_dev_panel.json"
V3=ROOT/"20261206_ap1_pacman_v3/run"
V2=ROOT/"20261204_ap1_pacman_v2/run"
EYE=ROOT/"20261206_saccade_cpu_cost/run/final"
SCORE=importlib.import_module("artifacts.experiments.20261205_pacman_v3_data.score")
DIAG=importlib.import_module("artifacts.experiments.20261204_ap1p_world_test.diagnose")
ACTIONS=("turn","straight","release","late")
N=96
BOOT=np.random.default_rng(22601).integers(N,size=(10000,N))


def interval(x,valid=None):
    x=np.asarray(x,dtype=np.float64)
    good=np.isfinite(x) if valid is None else np.asarray(valid)
    assert len(x)==N and good.any()
    cnt=good[BOOT].sum(1)
    boot=np.where(good,x,0.)[BOOT].sum(1)[cnt>0]/cnt[cnt>0]
    return [float(x[good].mean()),*np.quantile(boot,[.025,.975]).tolist()]


def success(pred,anchor,truth):
    first=SCORE.delta(pred[:,0],anchor)
    ref=SCORE.delta(truth[:,0,:2],anchor)
    return np.isfinite(first).all(-1)&(SCORE.norm(first)>=1.5)&(SCORE.aim(first,ref)>=.85)


def measure(panel,track):
    anchor,factual=SCORE.starts_and_targets(panel,ACTIONS)
    scores=SCORE.measure(panel,track)
    if all(track[k].shape[1]==panel["horizon"] for k in ACTIONS):
        scores["direction_readout"]={k:int(success(track[k],anchor,factual[k]).sum()) for k in ACTIONS}
    ex={k:factual[k][:,:,:2] for k in ACTIONS}
    p,q=(track[k][:,0] for k in ("turn","straight"))
    pt,qt=(ex[k][:,0] for k in ("turn","straight"))
    d=SCORE.delta(p,q)
    dx=SCORE.delta(pt,qt)
    # Fraction of real branch displacement recovered along its direction.
    contrast=(d*dx).sum(-1)/(dx**2).sum(-1)
    ep_dir={k:success(track[k],anchor,factual[k]) for k in ACTIONS}
    hits={}
    for h in (1,5,10,16):
        if h>track["turn"].shape[1]: break
        hits[str(h)]={k:(SCORE.norm(SCORE.delta(track[k][:,h-1],ex[k][:,h-1]))<=8) for k in ACTIONS}
    return scores,ep_dir,hits,contrast


def compare(panel,a,b):
    sa,da,ha,ca=measure(panel,a)
    sb,db,hb,cb=measure(panel,b)
    ret={"reference":sa,"candidate":sb,"first_direction_difference":{},"follow_difference":{}}
    for name in ACTIONS:
        ret["first_direction_difference"][name]=interval(db[name].astype(float)-da[name])
    ret["first_direction_difference"]["both"]=interval((db["turn"]&db["straight"]).astype(float)-(da["turn"]&da["straight"]))
    ret["follow_difference"]={h:{k:interval(hb[h][k].astype(float)-ha[h][k]) for k in ACTIONS} for h in hb}
    both=np.isfinite(ca)&np.isfinite(cb)
    ret["first_action_separation"]={"common_detected":int(both.sum()),
                                    "reference_fraction_projected":[float(np.median(ca[both])),*interval(ca,both)],
                                    "candidate_fraction_projected":[float(np.median(cb[both])),*interval(cb,both)],
                                    "difference_fraction_projected":interval(cb-ca,both),
                                    "conditional_correct_sign_reference":float((ca[both]>0).mean()),
                                    "conditional_correct_sign_candidate":float((cb[both]>0).mean())}
    anchor,factual=SCORE.starts_and_targets(panel,ACTIONS)
    ret["threshold_sensitivity"]={}
    for cosine in (.65,.75,.85,.95):
        for speed in (1.,1.5,2.):
            correct={}
            for key,tr in (("v2",a),("v3",b)):
                masks=[]
                for arm in ("turn","straight"):
                    d=SCORE.delta(tr[arm][:,0],anchor)
                    ref=SCORE.delta(factual[arm][:,0,:2],anchor)
                    masks.append(np.isfinite(d).all(1)&(SCORE.norm(d)>=speed)&(SCORE.aim(d,ref)>=cosine))
                correct[key]=masks[0]&masks[1]
            delta=correct["v3"].astype(float)-correct["v2"]
            ret["threshold_sensitivity"][f"cos={cosine},speed={speed}"]={"reference_count":int(correct["v2"].sum()),
                "candidate_count":int(correct["v3"].sum()),"paired_difference":interval(delta)}
    ret["recovery_descriptive"]={}
    for k,track,choice in (("reference",a,da),("candidate",b,db)):
        more={}
        for name in ("turn","straight"):
            err=SCORE.norm(SCORE.delta(track[name],factual[name][:,:,:2]))
            first=choice[name]
            more[name]={str(h):{"first_right_count":int((first & (err[:,h-1]<=8)).sum()),
                                  "first_wrong_count":int((~first & (err[:,h-1]<=8)).sum())}
                        for h in (5,10,16)}
        ret["recovery_descriptive"][k]=more
    return ret


def factual(panel,ckpt,reader_path):
    model,_=load_world(ckpt,torch.device("cpu"))
    reader=DIAG.Tracker().eval()
    state=torch.load(reader_path,weights_only=True,map_location="cpu")
    reader.load_state_dict(state["tracker"])
    out={}
    with torch.inference_mode():
        for name in ACTIONS:
            frames=[]
            for row in panel["trials"]:
                info=row["branches"][name]
                with (P/info["path"]).open("rb") as fp:
                    raw=zlib.decompress(fp.read(info["sizes"][0]))
                frames.append(np.pad(np.frombuffer(raw,np.uint8).reshape(288,224,3),((0,0),(32,32),(0,0))))
            batch=torch.from_numpy(np.stack(frames))
            pieces=[]
            for z in batch.split(12):
                p,_=model.perception.periphery(z)
                pieces.append(reader.read(p)[0])
            out[name]=torch.cat(pieces).numpy()[:,None]
    return out


def main():
    torch.set_num_threads(2)
    panel=json.loads(PANEL.read_text())
    expected=np.array([(r["key"],str(r["frame"])) for r in panel["trials"]])
    raw={}
    for name in ("v2","v3"):
        with np.load(V3/f"sealed_{name}_ckpt_10.npz") as tape:
            np.testing.assert_array_equal(tape["sites"].astype(str),expected)
            raw[name]={arm:tape[arm] for arm in ACTIONS}
    with np.load(EYE/"steering_traces.npz") as tape:
        eye={k:{arm:tape[f"{arm}_{k}_position"] for arm in ACTIONS} for k in ("uniform","learned")}
        looks={k:tape[f"turn_{k}_looks"][:,0] for k in eye}
    report={"panel_sha256":file_sha256(PANEL),"native_v3_minus_v2":compare(panel,raw["v2"],raw["v3"]),
            "eye_learned_minus_uniform":compare(panel,eye["uniform"],eye["learned"]),
            "first_dream_looks_differ":int(np.any(looks["learned"]!=looks["uniform"],1).sum())}
    floors={}
    for name,path in (("v2",V2),("v3",V3),("eye_v3",V3)):
        reader_path=(EYE if name=="eye_v3" else path/"diagnose")/"readers.pt"
        v=factual(panel,path/"world/ckpt_10.pt",reader_path)
        short={**panel,"horizon":1}
        short["trials"]=[{**row,"branches":{k:{**b,"states":b["states"][:1]} for k,b in row["branches"].items()}}
                         for row in panel["trials"]]
        floors[name]=SCORE.measure(short,v)
        print("factual floor",name,{k:r["first_direction_correct"] for k,r in floors[name]["arms"].items()},
              floors[name]["both_first_directions_correct"],flush=True)
    report["factual_readout_floors"]=floors
    (A/"paired.json").write_text(json.dumps(report,indent=2)+"\n")
    for name in ("native_v3_minus_v2","eye_learned_minus_uniform"):
        r=report[name]
        print(name,r["first_direction_difference"],r["first_action_separation"],flush=True)


if __name__=="__main__":
    main()
