"""Repeat split-output and anchored fits in the checkpoint's score units."""
import copy
import importlib
import json

import numpy as np
import torch

from .live_steps import D, L, OUT, S, T, V

A=importlib.import_module("artifacts.experiments.20261205_eye_rare_credit.anchored")


def main():
    torch.set_num_threads(2)
    L.DEV=S.DEV=V.DEV=A.DEV=torch.device("cpu")
    head=L.load_head(L.OUT/"head_49_49_120501.pt")
    x,reward,win,vision=torch.load(OUT/"new_tape.pt",map_location="cpu",weights_only=True)
    fresh=(x,x.gather(1,win[:,:4,None].expand(-1,-1,x.shape[-1])),reward,vision[:,:4])
    archive=S.broad(head)
    val,features,_=T.load()
    y=val["val"]["value"]
    rows=val["val"]["rows"]
    natural,event=rows[:,2]>0,rows[:,3]>0
    x=features["val"]
    policy=lambda net:.8*D.F.policy(D.F.predictions(x,net,head.mean,head.std),"joint",.125).numpy()+.2/49
    baseline=policy(head.net)
    result={}

    def record(name,net,parts=None):
        change=((policy(net)-baseline)[...,None]*y).sum(1)
        result[name]=[float(change[natural,1].mean()),float(change[event,0].mean())]
        state=dict(mean=head.mean,std=head.std,scale=head.scale)
        if parts is None:
            state["head"]=net.state_dict()
        else:
            state["parts"]=[q.state_dict() for q in parts]
        torch.save(state,OUT/f"live_{name}.pt")

    rew,vis=[copy.deepcopy(head) for _ in range(2)]
    S.train(rew,fresh,archive,(0,))
    S.train(vis,fresh,archive,(1,))
    for name,pair in (("output_split",(rew.net,vis.net)),("reward_update",(rew.net,head.net)),("vision_update",(head.net,vis.net))):
        record(name,S.Split(*pair),pair)
    a=A.sufficient_statistics(head,fresh)
    b=A.sufficient_statistics(head,archive)
    for penalty in (0,1,4,16,64):
        record(f"ridge_{penalty}",A.fit(head,a,b,penalty).net)
    print(result,flush=True)
    (OUT/"components_val.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    main()
