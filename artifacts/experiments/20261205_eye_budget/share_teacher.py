"""Time exact reuse of the physical stream in counterfactual source writes."""
import json

import numpy as np
import torch

from .live_steps import DEV, L, OUT, R, S, V, reward_for


class Audit(V.Policy):
    def __init__(self,*args):
        super().__init__(*args)
        self.results=[]

    def feedback(self,model,cfg,data,obs,ri,rs,t,cache,carry,inputs,mem,step):
        if step not in (3,11,19,27,35,43,51,59):
            return
        row=torch.arange(len(t),device=DEV)
        windows=torch.as_tensor(np.stack([self.random.permutation(49) for _ in row]),device=DEV)
        target=torch.as_tensor(self.random.integers(49,size=len(row)),device=DEV)
        def run(n,shared,features=None):
            return V.L.scores(model,cfg,obs,data,ri,rs,row,t,windows[:,:n],target,self.seed+step,
                              inputs,mem,cache,carry,share_source=shared,teacher_state=features)
        def warm(w):
            return reward_for(model,data,obs,rs,row,t,carry,w,return_features=True)
        def measure(fn):
            before,after=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
            before.record()
            for _ in range(3):
                fn()
            after.record()
            after.synchronize()
            return before.elapsed_time(after)/3
        for n in (4,10,49):
            reference=run(n,False)
            actual=run(n,True)
            delta=(reference-actual).float().abs()
            times={}
            for shared in (False,True) if step%16==3 else (True,False):
                times[shared]=measure(lambda:run(n,shared))
            self.results.append(dict(n=n,reference=times[False],shared=times[True],
                                     reward_max=float(delta[...,0].max()),vision_max=float(delta[...,1].max())))
        four=run(4,False)
        cached=run(4,False,warm(windows[:,:4]))
        torch.testing.assert_close(four,cached,rtol=.001,atol=.002)
        pooled=run(4,False,tuple(v[:,:4] for v in warm(windows)))
        err=pooled-four
        spread=err-err.mean(1,keepdim=True)
        self.results.append(dict(n="reward49_vision4",baseline=measure(lambda:(warm(windows),run(4,False))),
                                 reuse=measure(lambda:run(4,False,tuple(v[:,:4] for v in warm(windows)))),
                                 reward_rms=float(spread[...,0].square().mean().sqrt()),
                                 visual_rms=float(spread[...,1].square().mean().sqrt())))


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    model,cfg,teacher=V.load_world("mature")
    head=L.load_head(L.OUT/"head_49_49_120501.pt")
    eps,starts,_=S.fresh_sites(cfg)
    results=[]
    for j in (0,42):
        ids=np.arange(j,j+6)
        ctrl=Audit(model,[head],[.8],122242+j,False)
        R.run_batch(model,cfg,teacher,{},eps,ids,starts[ids],np.full(len(ids),-1),64,("uniform",),None,False,
                    tiles=True,policy_state=ctrl,score_predictions=False)
        results.extend(ctrl.results)
    (OUT/"shared_teacher.json").write_text(json.dumps(results,indent=2)+"\n")
    for n in (4,10,49):
        two=np.array([(z["reference"],z["shared"]) for z in results if z["n"]==n])
        print(n,np.median(two,axis=0),flush=True)
    rows=[z for z in results if z["n"]=="reward49_vision4"]
    print("reward49_vision4",{k:float(np.median([r[k] for r in rows])) for k in rows[0] if k!="n"},flush=True)


if __name__=="__main__":
    main()
