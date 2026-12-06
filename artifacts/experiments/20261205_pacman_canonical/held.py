"""Train an age-separated history route and score it against exact held actions."""
import collections
import importlib
import json
import sys

import numpy as np
import torch

from saccade.record_history import age_record

ARGS=sys.argv[1:]
sys.argv=sys.argv[:1]
P=importlib.import_module("artifacts.experiments.20261205_dynamic_record.pilot")
from .engine_tape import H, OUT, distance

D,G,M,R,TR,DEV=P.D,P.G,P.M,P.R,P.TR,P.DEV


class Older:
    def __init__(self,record,past):
        self.record=record
        self.past=collections.deque(past)
        self.width=len(past)

    def read(self,current):
        self.past.append(current)
        return age_record(self.record,self.past.popleft(),self.width)

    def write(self,*args):
        pass


class OracleNewest:
    def __init__(self,difference=None):
        self.difference=difference

    def read(self,current):
        return current if self.difference is None else current+self.difference

    def write(self,record,generated,real,_first):
        delta=(real[:,0].float()-generated[:,0].float())[...,None]*record.b
        self.difference=torch.cat((delta.real.flatten(-2),delta.imag.flatten(-2)),-1)


class PersistentRecord:
    def __init__(self,state):
        self.state=state

    def read(self,_raw):
        return self.state

    def write(self,record,_generated,noisy,first):
        _,after=record.scan(noisy,first,self.state)
        self.state=after[:,0]


def metrics(b,ref,alt):
    err=distance(b,ref)
    other=distance(b,alt)
    return np.isfinite(err)&(err<=8),np.isfinite(err)&(err<other)


def stats(values,seed):
    ix=np.random.default_rng(seed).integers(len(values),size=(4096,len(values)))
    return [float(values.mean()),*np.quantile(values[ix].mean(1),[.025,.975]).tolist()]


@torch.no_grad()
def evaluate(cfg,ck,mode,scratch_state=None,refit_readers=None,smoke=False):
    eps=D.load_split(cfg)["final"]
    data=json.loads((OUT/"held_panel.json").read_text())
    # Pair across exactly one preselected start per episode for uncertainty.
    per_episode={}
    for q in data:
        per_episode.setdefault(q["key"],q)
    sites=list(per_episode.values())
    assert len(sites)>=24,len(sites)
    if smoke:
        sites=sites[:2]
    assert all(eps[q["index"]].key==q["key"] for q in sites)
    tracker=R.Tracker().to(DEV).eval()
    tracker.load_state_dict(torch.load(R.OUT/"readers.pt",map_location=DEV,weights_only=True)["tracker"])
    if mode in ("baseline","oracle"):
        named=("native",)
    elif mode=="fork_final":
        named=("native","fork_control","fork_data")
    elif mode=="coupled_final":
        named=("native","older_clean","coupled")
    elif mode in ("scratch_half","persistent_half"):
        named=("native","scratch")
    else:
        named=("native","older_clean","older")
    nets={}
    for name in named:
        model=M.M0(cfg).to(DEV).eval()
        if name=="native":
            state=ck["model"]
        elif name=="scratch":
            state=scratch_state
        else:
            state=torch.load(OUT/f"{name}.pt",map_location="cpu",weights_only=True)
        model.load_state_dict(state)
        nets[name]=model
    if mode=="oracle":
        nets["oracle_newest"]=nets["native"]
        nets["real_refresh"]=nets["native"]
        ground={(x["key"],x["frame"]):x["values"] for x in map(json.loads,(OUT/"captured_engine.jsonl").read_text().splitlines())}
    reports={name:[] for name in nets}
    factual_floor={name:[] for name in nets}
    targets=[]
    originals=[]
    for j in range(0,len(sites),6):
        group=sites[j:j+6]
        n=len(group)
        choice=[max(q["options"],key=lambda x:x[1])[0] for q in group]
        position=np.asarray([q["real"][k] for q,k in zip(group,choice)])
        noop=np.asarray([q["real"]["0"] for q in group])
        targets.extend(position.tolist())
        originals.extend(noop.tolist())
        for name,model in nets.items():
            model_tracker=tracker if refit_readers is None else refit_readers[name]
            persistent=name=="scratch" and mode=="persistent_half"
            latest=name in ("coupled","scratch") and not persistent
            rng=np.random.default_rng(122830+j)
            looks=D.fixation_prior(rng,(n,H))
            warm=[]
            past=[]
            for q,k in zip(group,choice):
                episode,s=q["index"],q["frame"]
                _,states=R.game_pass(model,cfg,eps,episode,rng,[s],older_only=name=="older",latest_context=latest,
                                    fixed_context=mode=="persistent_half",persistent_context=persistent)
                if name=="older" or latest or persistent:
                    state,ring=states[s]
                    past.append(ring)
                else:
                    state=states[s]
                warm.append((*state,int(k)))
            packed=D.gather(eps,[[(q["index"],i+1,q["frame"]+t,*looks[i,t]) for t in range(H)]
                                for i,q in enumerate(group)])
            batch=TR.tensors(packed,DEV)
            with TR.autocast(DEV,cfg):
                factual=model.perception(batch["frames"],batch["fixation"])
            ans=[]
            floor=[]
            for arm in ("held","zero"):
                command=torch.as_tensor([int(k) if arm=="held" else 0 for k in choice],device=DEV)
                local={**batch,"action":command[:,None].expand(-1,H)}
                carry=[(*w[:5],int(k)) for w,k in zip(warm,command.tolist())]
                probe=Older(model.record,[torch.cat(z,0).to(DEV) for z in zip(*past)]) if name=="older" else None
                visible=factual
                rollout="native"
                if latest:
                    rollout="latest_context"
                    probe=OracleNewest(torch.cat(past,0).to(DEV))
                elif persistent:
                    rollout="persistent_context"
                    probe=PersistentRecord(torch.cat(past,0).to(DEV))
                if mode!="baseline":
                    actual=np.stack([np.fromfile(OUT/"held_rgb"/f"{q['key']}_{q['frame']}_{k}.rgb",np.uint8).reshape(H,288,224,3)
                                     for q,k in zip(group,command.tolist())])
                    actual=np.pad(actual,((0,0),(0,0),(0,0),(32,32),(0,0)))
                    with TR.autocast(DEV,cfg):
                        engine=model.perception(torch.from_numpy(actual).to(DEV),batch["fixation"])
                    decoded=model_tracker.read(engine.p.flatten(0,1).float())[0].reshape(n,H,2).cpu().numpy()
                    floor.append(distance(decoded,(position if arm=="held" else noop)[...,:2]))
                if name in ("oracle_newest","real_refresh"):
                    visible=engine
                    if name=="oracle_newest":
                        probe=OracleNewest()
                    else:
                        game=[ground[q["key"],q["frame"]][str(k)] for q,k in zip(group,command.tolist())]
                        actual_state=torch.as_tensor([x["states"] for x in game],device=DEV)
                        scores=torch.cat((torch.as_tensor([x["anchor"][2] for x in game],device=DEV)[:,None],actual_state[...,2]),1)
                        local["reward"]=scores.diff(1).float()
                        local["terminated"]=actual_state[...,5]==4
                        rollout="real_everything"
                prediction,_=G.do_roll(model,cfg,carry,visible,local,local["fixation"],rollout,122831+j,model_tracker,record_probe=probe)
                ans.append(prediction)
            reports[name].append(np.stack(ans,1))
            if floor:
                factual_floor[name].append(np.stack(floor,1))
        print("held tests",j+n,len(sites),flush=True)
    target=np.asarray(targets)
    none=np.asarray(originals)
    arr={k:np.concatenate(z) for k,z in reports.items()}
    out={}
    metrics_by_model={}
    for k,track in arr.items():
        hit,near=metrics(track[:,0],target[...,:2],none[...,:2])
        zero_hit,zero_near=metrics(track[:,1],target[...,:2],none[...,:2])
        out[k]=dict(n=len(hit),hit=hit.mean(0).tolist(),near=near.mean(0).tolist(),zero_hit=zero_hit.mean(0).tolist(),
                    zero_near=zero_near.mean(0).tolist(),
                    hit_effect=[stats(hit[:,t].astype(float)-zero_hit[:,t],122833) for t in range(H)])
        metrics_by_model[k]=hit,near
    for k,values in metrics_by_model.items():
        for ref in (x for x in ("native","older_clean","fork_control") if x in metrics_by_model):
            out[k][f"vs_{ref}"]=[stats(values[0][:,t].astype(float)-metrics_by_model[ref][0][:,t],122834) for t in range(H)]
        if factual_floor[k]:
            decoded=np.concatenate(factual_floor[k])
            out[k]["factual_hit"]=float((decoded<=8).mean())
            out[k]["factual_median_px"]=float(np.nanmedian(decoded))
    tag=f"{mode}_smoke" if smoke else mode
    (OUT/f"held_{tag}.json").write_text(json.dumps(out,indent=2)+"\n")
    np.savez(OUT/f"held_{tag}_rows.npz",**arr,truth=target,noop=none,sites=np.array([(q["key"],q["frame"]) for q in sites]))
    print({k:(v["hit"][4],v["hit"][9],v["hit_effect"][4]) for k,v in out.items()},flush=True)


def main():
    torch.set_num_threads(2)
    ck=torch.load(R.W.CKPT,map_location="cpu",weights_only=False)
    cfg=ck["cfg"]
    P.OUT=OUT
    mode=ARGS[0]
    if mode in ("fork_data","fork_control"):
        cfg["data"]["corpus"]=str((OUT/mode).relative_to(TR.ROOT))
        cfg["data"]["monitor_fraction"]=0
        P.fit(cfg,ck,mode,int(ARGS[1]))
    elif mode in ("older","older_clean","coupled"):
        P.fit(cfg,ck,mode,int(ARGS[1]))
    else:
        evaluate(cfg,ck,mode)


if __name__=="__main__":
    main()
