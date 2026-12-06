"""Check whether the newest-write effect transfers to Craftax mobs."""
import importlib
import json

import numpy as np
import torch

from .engine_tape import OUT

B=importlib.import_module("artifacts.experiments.20261119_s2.s2b")


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    model,cfg,reader,head,policy=B.setup()
    assert not model.record.fovea
    labels=dict(np.load(B.S.LABELS/"s0_dev_labels.npz"))
    all_rows,all_plans=B.S2.bank()
    rng=np.random.default_rng(122869)
    pick=rng.permutation(len(all_rows))[:128]
    rows,plans=all_rows[pick],all_plans[pick]
    eps=np.unique(rows[:,0])
    sub={e:i for i,e in enumerate(eps)}
    encoded=B.S.encode(model,B.S2.sublabels(labels,eps),cfg)
    grids=B.G.episode_grids(labels)
    results={}
    outputs={}
    episode_index=np.unique(rows[:,0],return_inverse=True)[1]
    n_episodes=int(episode_index.max()+1)
    bootstrap=rng.integers(n_episodes,size=(4096,n_episodes))
    survival_counts={}
    for arm in ("free","dread_newest","dread_older","dread_real"):
        z=B.S2.stack(B.rollout(model,cfg,reader,head,policy,encoded,sub,grids,rows,plans,mode=arm,mf=2,
                              seed=122870,gaze="recorded"),len(rows))
        outputs[arm]=z
        if arm!="free":
            np.testing.assert_array_equal(outputs["free"]["m_grid"][:,:,:2],z["m_grid"][:,:,:2])
        alive=np.concatenate((np.ones((*z["m_done"].shape[:-1],1),dtype=bool),~np.maximum.accumulate(z["m_done"].astype(bool),-1)),-1)
        count=(z["m_grid"]>0).sum((-1,-2))
        results[arm]=dict(mob_alive=(np.sum(count*alive,(0,1))/np.sum(alive,(0,1))).tolist(),
                          mob_unconditional=count.mean((0,1)).tolist(),alive=alive.mean((0,1)).tolist())
        sums=np.zeros((n_episodes,count.shape[-1]))
        den=np.zeros_like(sums)
        np.add.at(sums,episode_index,(count*alive).sum(1))
        np.add.at(den,episode_index,alive.sum(1))
        survive=sums[bootstrap].sum(1)/den[bootstrap].sum(1).clip(min=1)
        survival_counts[arm]=survive
        results[arm]["delta_interval_vs_free"]=np.quantile(survive-survival_counts["free"],[.025,.975],axis=0).T.tolist()
        print(arm,float(results[arm]["mob_alive"][-1]),flush=True)
    np.savez_compressed(OUT/"craftax_age_rows.npz",**{f"{a}_{k}":z[k] for a,z in outputs.items() for k in ("m_grid","m_done","m_hud")},episodes=rows[:,0])
    (OUT/"craftax_age.json").write_text(json.dumps(results,indent=2)+"\n")


if __name__=="__main__":
    main()
