"""Independent FINAL replication of the no-extra-pass record writer."""
import json

import numpy as np
import torch

from .grafts import D, DEV, OUT, R, STEPS, TR, do_roll


def panels(cfg):
    eps=D.load_split(cfg)["final"]
    with np.load(OUT.parents[1]/"20261204_pacman_corpus_v2/run/positions_v2.npz") as tape:
        offsets=np.r_[0,np.cumsum(tape["lengths"])]
        ind={str(k):i for i,k in enumerate(tape["keys"])}
        positions=tape["pos"]
    rng=np.random.default_rng(121809)
    natural,held=[],[]
    for i in rng.permutation(len(eps)):
        ep=eps[i]
        fields=D.episode_fields(ep)
        st=fields["game_state"].numpy()
        commands=fields["actions_taken"].numpy()
        off=offsets[ind[ep.key]]
        p=positions[off:off+len(st)]
        pool=np.arange(96,min(len(st)-STEPS-1,500))
        sites=pool[np.stack([(st[pool+d]==0)&np.isfinite(p[pool+d]).all(1) for d in range(-2,STEPS)]).all(0)]
        if not len(sites):
            continue
        if len(natural)<96:
            s=int(rng.choice(sites))
            natural.append((int(i),s,p[s:s+STEPS]))
        if len(held)<64:
            fixed=commands[sites-1]
            stable=np.stack([commands[sites+d]==fixed for d in range(4)]).all(0)&(fixed!=0)
            delta=np.diff(p[sites[:,None]+np.arange(-2,5)],axis=1)
            delta[...,0]=(delta[...,0]+112)%224-112
            axis=np.abs(delta).argmax(-1)
            dominant=np.take_along_axis(delta,axis[...,None],-1)[...,0]
            direction=2*axis+(dominant>0)
            turn=((direction[:,1:]!=direction[:,:-1])&(np.abs(dominant[:,1:])>=2.7)
                  &(np.abs(dominant[:,:-1])>=2.7)).any(1)
            eligible=sites[stable&turn]
            if len(eligible):
                s=int(rng.choice(eligible))
                held.append((int(i),s,p[s:s+STEPS]))
    assert len(natural)>=80 and len(held)>=40,(len(natural),len(held))
    return eps,{"recorded":natural,"held_turn":held}


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    model,cfg=R.load()
    trk=R.Tracker().to(DEV).eval()
    trk.load_state_dict(torch.load(R.OUT/"readers.pt",map_location=DEV,weights_only=True)["tracker"])
    eps,groups=panels(cfg)
    report={}
    for tag,sites in groups.items():
        result={"native":[],"context_estimate":[]}
        for j in range(0,len(sites),6):
            local=sites[j:j+6]
            rng=np.random.default_rng(121810+j)
            looks=D.fixation_prior(rng,(len(local),STEPS))
            warm=[]
            for i,s,_ in local:
                _,w=R.game_pass(model,cfg,eps,i,rng,[s])
                warm.append((*w[s],int(D.episode_fields(eps[i])["actions_taken"][s-1])))
            tape=D.gather(eps,[[(i,k+1,s+t,*looks[k,t]) for t in range(STEPS)] for k,(i,s,_) in enumerate(local)])
            data=TR.tensors(tape,DEV)
            with TR.autocast(DEV,cfg):
                obs=model.perception(data["frames"],data["fixation"])
            for arm in result:
                pred,_=do_roll(model,cfg,warm,obs,data,data["fixation"],arm,121811+j,trk)
                result[arm].append(R.gap(pred,np.asarray([p for _,_,p in local])))
            print(tag,j+len(local),len(sites),flush=True)
        values={k:np.concatenate(v) for k,v in result.items()}
        rng=np.random.default_rng(121812)
        ix=rng.integers(len(sites),size=(4096,len(sites)))
        delta=(values["context_estimate"]<=8).astype(float)-(values["native"]<=8)
        record=dict(n=len(sites),delta=delta.mean(0).tolist(),
                    paired_ci=np.quantile(delta[ix].mean(1),[.025,.975],axis=0).T.tolist(),
                    hits={k:(z<=8).mean(0).tolist() for k,z in values.items()},
                    median_px={k:np.nanmedian(z,axis=0).tolist() for k,z in values.items()},
                    lost={k:(~np.isfinite(z)).mean(0).tolist() for k,z in values.items()})
        report[tag]=record
        print(tag,record["n"],record["delta"][4],record["delta"][9],flush=True)
        np.savez(OUT/f"context_confirm_{tag}_rows.npz",**values,
                 sites=np.array([(eps[i].key,s) for i,s,_ in sites]))
        (OUT/"context_confirm.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main()
