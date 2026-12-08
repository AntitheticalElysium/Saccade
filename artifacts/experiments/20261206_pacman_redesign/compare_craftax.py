"""Verify unique Craftax events and their visits in the fitted P1.5 training stream."""
import json
from pathlib import Path

import numpy as np
import torch
from craftax.craftax_classic.constants import Achievement, BlockType, Action

from saccade import data as D, chooser as C, train as T

HERE=Path(__file__).resolve().parent
ROOT=D.ROOT
RUN=HERE.parent/"20261116_p15"/"run"
LABELS=ROOT/"artifacts/eda/s0/s0_train_labels.npz"


def main():
    ck=torch.load(RUN/"ckpt_10.pt",map_location="cpu",mmap=True,weights_only=False)
    assert ck["provenance"]["manifest_sha256"]==T.file_sha256(D.RP.STORE/"manifest.json")
    eps=D.load_split(ck["cfg"])["train"]
    with np.load(LABELS) as f:
        span=np.r_[0,np.cumsum(f["ep_T"]+1)]
        aspan=np.r_[0,np.cumsum(f["ep_T"])]
        lookup={(int(sh),int(sl)):i for i,(sh,sl) in enumerate(zip(f["ep_shard"],f["ep_slot"]))}
        selected=[lookup[e.shard,e.slot] for e in eps]
        idx=np.concatenate([np.arange(span[i],span[i+1]) for i in selected])
        aidx=np.concatenate([np.arange(aspan[i],aspan[i+1]) for i in selected])
        at=f["t_action"][aidx]
        terminated=f["t_terminated"][aidx]
        reward=f["t_reward"][aidx]
        sources={k:f[k][idx] for k in ("s_inv","s_ach","s_body","s_sleep","s_dir","s_view")}
        denominator=int(np.sum(f["ep_T"][selected]))
    eps_offsets=np.r_[0,np.cumsum([e.T+1 for e in eps])]
    end=np.ones(len(idx),bool)
    end[eps_offsets[:-1]]=False
    cur=np.flatnonzero(end)
    prev=cur-1
    assert len(cur)==len(at)==denominator
    trace=np.memmap(RUN/"gaze.bin",dtype=C.TRACE,mode="r")
    assert len(trace)==ck["state"]["frames"]==ck["fixation_controller"]["trace_rows"]
    visits=np.zeros(len(idx),dtype=np.int32)
    for lo in range(0,len(trace),500_000):
        z=trace[lo:lo+500_000]["target"]
        visits+=np.bincount(z[z>=0],minlength=len(idx)).astype(np.int32)
    visits=visits[cur]
    episode=np.repeat(np.arange(len(eps),dtype=np.int32),[x.T for x in eps])
    out={}
    def event(k,mask):
        out[k]={"unique_transitions":int(mask.sum()),"actual_target_visits":int(visits[mask].sum()),
                "distinct_episodes":len(np.unique(episode[mask]))}
    inv=sources["s_inv"]
    change=inv[cur]-inv[prev]
    facing=sources["s_dir"][prev]
    dirs=np.array([[0,0],[0,-1],[0,1],[-1,0],[1,0]])
    rr,cc=3+dirs[facing,0],4+dirs[facing,1]
    block=sources["s_view"][prev,rr,cc]
    awake=~sources["s_sleep"][prev]
    for resource,col,tile,tool in (("wood",0,"TREE",None),("stone",1,"STONE",6),
                                    ("coal",2,"COAL",6),("iron",3,"IRON",7),("diamond",4,"DIAMOND",8)):
        event(resource+"_positive",change[:,col]>0)
        event(resource+"_plus_one",change[:,col]==1)
        gate=(at==Action.DO.value)&awake&(block==BlockType[tile].value)
        if tool is not None: gate&=inv[prev,tool]>=1
        event(resource+"_exact_mining",gate&(change[:,col]==1))
        for count in range(9):
            event(f"{resource}_{count}_to_{count+1}",gate&(inv[prev,col]==count)&(change[:,col]==1))
    for item in Achievement:
        k=int(item.value)
        event(item.name.lower()+"_first",~sources["s_ach"][prev,k]&sources["s_ach"][cur,k])
    event("wake",sources["s_sleep"][prev]&~sources["s_sleep"][cur])
    event("health_drop",sources["s_body"][cur,0]<sources["s_body"][prev,0])
    event("terminal",terminated)
    event("positive_reward",reward>0)
    event("move_or_do_or_place",(at!=Action.NOOP.value)&(at!=Action.SLEEP.value))
    assert out["stone_2_to_3"]["unique_transitions"]==8496 and out["stone_2_to_3"]["actual_target_visits"]==89210, out["stone_2_to_3"]
    assert out["wood_2_to_3"]["unique_transitions"]==15084 and out["wood_2_to_3"]["actual_target_visits"]==158377
    report=dict(manifest_sha256=ck["provenance"]["manifest_sha256"],episodes=len(eps),optimizer_transitions=denominator,
                budget=int(ck["state"]["frames"]),target_visits=int(visits.sum()),events=out)
    (HERE/"craftax_coverage.json").write_text(json.dumps(report,indent=2)+"\n")
    for k,n in out.items():
        if any(x in k for x in ("first","positive","mining","terminal","health_drop")):
            print(k,n)

if __name__=="__main__":
    main()
