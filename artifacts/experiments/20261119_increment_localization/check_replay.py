"""Compare CPU belief replay with the checkpoint's saved training carry/cache."""
import json

import numpy as np
import torch

from saccade.chooser import CENTRES, TRACE

from .localize import D, EXP, HERE, M, RUNS, S, load, mamba3_cpu, record_tape


@torch.no_grad()
def main():
    M.FunctionalMamba3.forward=mamba3_cpu
    output={}
    for name,directory in (("p15",RUNS["p15"]),("hud",RUNS["hud"])):
        root=EXP/directory/"run"
        ck=torch.load(root/"ckpt_10.pt",map_location="cpu",mmap=True,weights_only=False)
        model,cfg,_=load(name,10)
        episodes=D.load_split(cfg)["train"]
        frames=D.frame_offsets(episodes)
        x=torch.as_tensor(CENTRES).long()
        rows=[]
        candidates=[(row,*hist[-1][:3]) for row,hist in enumerate(ck["streams"]["hist"])
                    if hist and 24<=hist[-1][2]<=512]
        select=sorted(candidates,key=lambda z:z[-1])
        if len(select)>6:
            select=[select[i] for i in np.linspace(0,len(select)-1,6).astype(int)]
        trace=np.memmap(root/"gaze.bin",dtype=TRACE,mode="r")
        for rr,e,uid,t in select:
            picks=trace[trace["episode"]==uid]
            offset=picks["target"]-frames[e]
            idx=np.where(picks["target"]==-1,0,offset)
            ix=np.argsort(idx)
            assert np.array_equal(idx[ix],np.arange(t+1)), (name,rr,idx[:10],len(idx),t)
            fix=x[torch.from_numpy(picks["window"][ix].astype(np.int64))][None]
            ep=episodes[e]
            f=D.RP.episode_fields(ep.shard,ep.slot)
            hist=model.perception(f["observations"][:t+1][None],fix)
            actions=f["actions_taken"][:t+1][None].long()
            if actions.shape[1]==t:
                actions=torch.cat([actions,torch.zeros(1,1,dtype=torch.long)],1)
            r=torch.cat([torch.zeros(1),f["rewards"][:t].float()])[None]
            done=torch.cat([torch.zeros(1,dtype=torch.bool),f["terminated"][:t]])[None]
            reads,_=record_tape(model,hist.p,0)
            tokens=model.belief.tokens(S.embed(model,hist,reads),r,done,actions)
            b,_=model.belief(tokens,model.belief.initial(1,"cpu"))
            got=b[0,-1].float()
            ref=ck["cache"][rr,-1].float()
            rms=float((got-ref).square().mean().sqrt())
            rows.append({"stream":rr,"episode_instance":int(uid),"step":t,"rms":rms,
                         "cosine":float(torch.nn.functional.cosine_similarity(got,ref,dim=0))})
        output[name]=rows
        print(name,rows,flush=True)
    (HERE/"CPU_REPLAY_CHECK.json").write_text(json.dumps(output,indent=2)+"\n")


if __name__=="__main__":
    main()
