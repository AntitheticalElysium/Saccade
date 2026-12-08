"""Select using validation only, then test one long-fit checkpoint and its control."""
import importlib
import json

import numpy as np
import torch

from .train import L, OUT, R, V

P=importlib.import_module("artifacts.experiments.20261205_eye_release.panel")


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    ledger=json.loads((OUT/"rounds.json").read_text())
    assert len(ledger)==8
    viable=[z for z in ledger if min(z["dense"]["validation"])>=0]
    chosen=max(viable or ledger,key=lambda z:z["dense"]["validation"][1])
    steps=chosen["head_updates"]
    (OUT/"selection.json").write_text(json.dumps(dict(chosen=steps,qualified_on_val=[z["head_updates"] for z in viable]),indent=2)+"\n")
    model,cfg,teacher=V.load_world("mature")
    heads=[L.load_head(p) for p in (L.B.OUT/"head_120501.pt",L.OUT/"head_49_49_120501.pt",OUT/f"dense_{steps}.pt",OUT/f"sparse_{steps}.pt")]
    event,natural=P.pool(cfg,False,extra=(P.OUT,),max_anchor=430)
    names=("original","bootstrap","dense","sparse")
    result={}
    for tag,group in (("visual",natural),("rare",event)):
        eps,starts=zip(*group)
        st=np.asarray(starts)
        length=64 if tag=="visual" else 26
        y=np.empty((len(eps),len(heads)),np.float32)
        done=0
        for ids in P.batches(eps,st,length):
            seed=122605+int(ids[0])
            if tag=="rare":
                policy=L.DensePolicy(model,heads,[.8]*len(heads),seed,False,dense=(),anchor=True)
            else:
                policy=V.Policy(model,heads,[.8]*len(heads),seed,False)
            data=R.run_batch(model,cfg,teacher,{},eps,ids,st[ids],np.full(len(ids),-1),length,
                             ("uniform",)*len(heads),None,False,tiles=True,policy_state=policy,score_predictions=tag=="visual")
            if tag=="rare":
                assert (data["reward"][:,24]<R.RISK).all()
                y[ids]=np.diagonal(policy.credit[0][0],axis1=1,axis2=2)
            else:
                y[ids]=np.nanmean(np.moveaxis(data["visual"],2,1).reshape(len(ids),len(heads),-1),axis=-1)
            if (done+len(ids))//24!=done//24:
                print(tag,done+len(ids),len(eps),flush=True)
            done+=len(ids)
        assert done==len(eps) and np.isfinite(y).all()
        result[tag]=dict(n=len(y),delta={k:P.stats(y[:,j]-y[:,0],122606) for j,k in enumerate(names)})
        (OUT/"guard.json").write_text(json.dumps(result,indent=2)+"\n")
        np.savez(OUT/f"guard_{tag}_rows.npz",value=y,names=names,sources=np.asarray([R.episode_id(e) for e in eps]))
        print(result[tag],flush=True)


if __name__=="__main__":
    main()
