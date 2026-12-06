"""Locate the record's harmful consumer and test no-training sampling repairs."""
import numpy as np
import torch
import json

from .grafts import D,DEV,OUT,R,STEPS,TR,do_roll,panel

ARMS=("native","record_into_world","record_into_belief","frozen_record","decay_record","weak_record")


@torch.no_grad()
def main(arms=ARMS,stem="record_control"):
    torch.set_num_threads(2)
    model,cfg=R.load()
    trk=R.Tracker().to(DEV).eval()
    trk.load_state_dict(torch.load(R.OUT/"readers.pt",map_location=DEV,weights_only=True)["tracker"])
    eps,sites,positions=panel(cfg)
    results={a:[] for a in arms}
    read_errors=[]
    for j in range(0,len(sites),6):
        local=sites[j:j+6]
        warm=[]
        rng=np.random.default_rng(121552+j)
        looks=D.fixation_prior(rng,(len(local),STEPS))
        for e,s in local:
            _,w=R.game_pass(model,cfg,eps,e,rng,[s])
            warm.append((*w[s],int(D.episode_fields(eps[e])["actions_taken"][s-1])))
        tape=D.gather(eps,[[(e,q+1,s+i,*looks[q,i]) for i in range(STEPS)] for q,(e,s) in enumerate(local)])
        data=TR.tensors(tape,DEV)
        with TR.autocast(DEV,cfg):
            obs=model.perception(data["frames"],data["fixation"])
        for a in arms:
            stats=[] if a=="context_estimate" else None
            y,_=do_roll(model,cfg,warm,obs,data,data["fixation"],a,121553+j,trk,stats=stats)
            results[a].append(R.gap(y,np.asarray(positions[j:j+len(local)])))
            if stats is not None:
                read_errors.extend([dict(batch=len(local),step=k+1,**s) for k,s in enumerate(stats)])
        print(j+len(local),len(sites),flush=True)
    actual={k:np.concatenate(x) for k,x in results.items()}
    old=np.load(OUT/"grafts_rows.npz")
    np.testing.assert_allclose(old["native"],actual["native"],rtol=0,atol=0,equal_nan=True)
    bootstrap=np.random.default_rng(121560).integers(len(sites),size=(4096,len(sites)))
    out={}
    for a,x in actual.items():
        within=x<=8
        d=within.astype(float)-(actual["native"]<=8)
        out[a]=dict(hits=within.mean(0).tolist(),delta=d.mean(0).tolist(),
                    interval=np.quantile(d[bootstrap].mean(1),[.025,.975],axis=0).T.tolist())
    print({a:(z["hits"][-1],z["interval"][-1]) for a,z in out.items()},flush=True)
    if read_errors:
        out["record_write_errors"]=read_errors
    (OUT/f"{stem}.json").write_text(json.dumps(out,indent=2)+"\n")
    np.savez(OUT/f"{stem}_rows.npz",**actual)


if __name__=="__main__":
    main()
