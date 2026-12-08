"""Separate the belief, the record and local positional evidence."""
import json

import numpy as np
import torch

from .grafts import D,DEV,M,OUT,R,STEPS,TR,do_roll, panel

ARMS=("native","record_only","belief_only","real_lighting","project_coarse","player_local","outside_player")


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    model,cfg=R.load()
    tracker=R.Tracker().to(DEV).eval()
    tracker.load_state_dict(torch.load(R.OUT/"readers.pt",map_location=DEV,weights_only=True)["tracker"])
    eps,sites,positions=panel(cfg)
    results={a:[] for a in ARMS}
    errors=[]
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
        pos=np.asarray(positions[j:j+len(local)])
        pp=torch.as_tensor(pos,device=DEV)
        run_stats=[]
        for arm in ARMS:
            y,_=do_roll(model,cfg,warm,obs,data,data["fixation"],arm,121553+j,tracker,pp,
                        run_stats if arm=="native" else None)
            results[arm].append(R.gap(y,pos))
        errors.append(run_stats)
        print(j+len(local),len(sites),flush=True)
    actual={k:np.concatenate(v) for k,v in results.items()}
    old=np.load(OUT/"grafts_rows.npz")
    np.testing.assert_array_equal(old["sites"],np.asarray(sites))
    np.testing.assert_allclose(actual["native"],old["native"],rtol=0,atol=0,equal_nan=True)
    idx=np.random.default_rng(121560).integers(len(sites),size=(4096,len(sites)))
    scores={}
    for name,err in actual.items():
        hit=err<=8
        delta=hit.astype(float)-(actual["native"]<=8)
        scores[name]=dict(within8=hit.mean(0).tolist(),delta=delta.mean(0).tolist(),
                          interval=np.quantile(delta[idx].mean(1),[.025,.975],axis=0).T.tolist())
    stats={k:[float(np.mean([part[t][k] for part in errors])) for t in range(STEPS)] for k in errors[0][0]}
    (OUT/"state_split.json").write_text(json.dumps(dict(scores=scores,stats=stats),indent=2)+"\n")
    np.savez(OUT/"state_split_rows.npz",**actual)
    print({k:[s["within8"][i] for i in (0,4,9)] for k,s in scores.items()},flush=True)
    print(stats,flush=True)


if __name__=="__main__":
    main()
