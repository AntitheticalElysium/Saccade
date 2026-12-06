"""Decompose feedback by the age and the frequency of erroneous writes."""
import importlib
import json
from pathlib import Path

import numpy as np
import torch

P=importlib.import_module("artifacts.experiments.20261205_pacman_rollout_cause.grafts")
Q=importlib.import_module("artifacts.experiments.20261205_pacman_rollout_cause.context_confirm")
D,M,R,TR,DEV,H=P.D,P.M,P.R,P.TR,P.DEV,P.STEPS
OUT=Path(__file__).resolve().parent/"run"


class Probe:
    def __init__(self,kind,anchor=None):
        self.kind=kind
        self.anchor=anchor
        self.diff=[]
        self.corrected=None

    def read(self,current):
        return current if self.corrected is None else current+self.corrected

    def write(self,rec,generated,real,first):
        group,lo,hi=self.kind
        delta=(self.anchor-generated if group=="anchor" else real-generated).float()
        self.diff.append(delta)
        if group in ("age","anchor"):
            indices=[i for i in range(len(self.diff)) if lo<=len(self.diff)-1-i<hi]
            if not indices:
                self.corrected=None
                return
            tape=torch.zeros_like(torch.cat(self.diff,1))
            tape[:,indices]=torch.cat([self.diff[i] for i in indices],1)
            a,b=rec.a,rec.b
            past=torch.arange(tape.shape[1]-1,-1,-1,device=DEV)
            state=torch.einsum("ntpc,tm->npcm",tape.to(a.dtype),a[None]**past[:,None]*b[None])
            self.corrected=torch.cat((state.real.flatten(-2),state.imag.flatten(-2)),-1)
        else:
            prev=rec.zero(len(delta),DEV) if self.corrected is None else self.corrected
            mode=torch.arange(len(rec.a),device=DEV)
            mask=((lo<=mode)&(mode<hi)).repeat(rec.channels).repeat(2)
            _,state=rec.scan(rec.input(delta),first,prev)
            self.corrected=state[:,0]*mask


def arms(confirm=False):
    if confirm:
        return {"native":None,"latest_write":("age",0,1),"age_0_2":("age",0,3),
                "age_3_9":("age",3,10)}
    return {"native":None,"all_oracle":("age",0,99),"age_0_2":("age",0,3),
            "age_3_5":("age",3,6),"age_6_9":("age",6,10),"modes_0_7":("mode",0,8),
            "modes_8_15":("mode",8,16),"modes_16_31":("mode",16,32),
            "tail_4":("anchor",4,99),"tail_8":("anchor",8,99)}


@torch.no_grad()
def main(confirm=False):
    torch.set_num_threads(2)
    model,cfg=R.load()
    assert not model.record.fovea
    ref=R.Tracker().to(DEV).eval()
    ref.load_state_dict(torch.load(R.OUT/"readers.pt",map_location=DEV,weights_only=True)["tracker"])
    if confirm:
        eps,groups=Q.panels(cfg)
        sites=[(i,s) for i,s,_ in groups["recorded"]]
        pos=[p for _,_,p in groups["recorded"]]
    else:
        eps,sites,pos=P.panel(cfg)
    variants=arms(confirm)
    errors={k:[] for k in variants}
    for j in range(0,len(sites),6):
        local=sites[j:j+6]
        n=len(local)
        rng=np.random.default_rng((122126 if confirm else 121552)+j)
        fix=D.fixation_prior(rng,(n,H))
        warm=[]
        for ep,s in local:
            _,w=R.game_pass(model,cfg,eps,ep,rng,[s])
            warm.append((*w[s],int(D.episode_fields(eps[ep])["actions_taken"][s-1])))
        chunk=D.gather(eps,[[(ep,k+1,s+t,*fix[k,t]) for t in range(H)] for k,(ep,s) in enumerate(local)])
        data=TR.tensors(chunk,DEV)
        images=np.stack([D.frames_of(eps[ep],s-1,s-1) for ep,s in local])
        with TR.autocast(DEV,cfg):
            last=model.perception(torch.from_numpy(images).to(DEV),data["fixation"][:,:1]).p
            observed=model.perception(data["frames"],data["fixation"])
        for name,kind in variants.items():
            probe=Probe(kind,last) if kind else None
            y,_=P.do_roll(model,cfg,warm,observed,data,data["fixation"],"native",
                          (122127 if confirm else 121553)+j,ref,record_probe=probe)
            errors[name].append(R.gap(y,np.asarray(pos[j:j+n])))
        print(j+n,len(sites),flush=True)
    errors={k:np.concatenate(v) for k,v in errors.items()}
    if not confirm:
        with np.load(P.OUT/"record_control_rows.npz") as old:
            np.testing.assert_array_equal(errors["native"]<=8,old["native"]<=8)
    ix=np.random.default_rng(122128).integers(len(sites),size=(4096,len(sites)))
    results={}
    for name,z in errors.items():
        hit=z<=8
        d=hit.astype(float)-(errors["native"]<=8)
        results[name]=dict(hit=hit.mean(0).tolist(),delta=d.mean(0).tolist(),interval=np.quantile(d[ix].mean(1),[.025,.975],axis=0).T.tolist())
    OUT.mkdir(exist_ok=True)
    tag="final" if confirm else "causal"
    (OUT/f"{tag}.json").write_text(json.dumps(results,indent=2)+"\n")
    np.savez(OUT/f"{tag}_rows.npz",**errors,sites=np.array(sites))
    print({k:(v["hit"][-1],v["interval"][-1]) for k,v in results.items()},flush=True)


if __name__=="__main__":
    import sys
    main("final" in sys.argv)
