"""Read-only independent checks of guided P1 commit 3d5eea60.

No production launch or source edits. Stream checks operate on records only.
Launcher validation tests replace the trainer with a recorder, never an optimizer.
"""
import copy
import hashlib
import importlib
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

L = importlib.import_module("artifacts.experiments.20261030_p1_guided.train_guided")
D,TR,FT2,M05=L.D,L.TR,L.FT2,L.M05
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]


def main():
    cfg=TR.load_cfg();split=D.load_split(cfg);off=D.frame_offsets(split["train"])
    place=np.load(M05.PLACE)
    baseline=torch.load(ROOT/"artifacts/saccade_m0/p1_world1/ckpt_10.pt",weights_only=False,map_location="cpu")
    prov=TR.run_provenance(cfg)
    report={"baseline_config_matches":baseline["cfg"]==cfg,
            "baseline_provenance_matches":{k:baseline["provenance"][k]==prov[k] for k in ("source_sha256","manifest_sha256","targets_sha256","torch")}}
    expected=M05.place_all(split)
    report["placement"]={"matches_regenerated_rule":bool(np.array_equal(place,expected)),"frames":len(place),
        "placed":int((place[:,0]>=0).sum()),"first_frames_unplaced":bool((place[off[:-1],0]<0).all()),
        "hash_matches":TR.file_sha256(M05.PLACE)==L.PLACE_SHA256}
    del expected,baseline
    orig_gather=D.gather
    D.gather=lambda eps,recs,offsets=None:recs
    try:
        make=lambda cls,**kw:cls(split["train"],16,8,seed=1,targets_offsets=off,**kw)
        base,ung,guided=make(D.Streams),make(FT2.GuidedStreams,place=None),make(FT2.GuidedStreams,place=place)
        s={"frames":0,"prefix_rows":0,"placed":0,"episodes_started":0,"phase_transition_checked":False}
        previous=None
        # Cross a complete queue pass, then change chunk size. Compare reused prefixes too.
        for steps,n in ((64,2600),(256,30)):
            for j in range(n):
                rb,ru,rg=base.next(steps),ung.next(steps),guided.next(steps)
                assert rb==ru
                for i,(br,gr) in enumerate(zip(rb,rg)):
                    if previous is not None:assert gr[:8]==previous[i][-8:]
                    for col,(a,b) in enumerate(zip(br,gr)):
                        if a is None:assert b is None;continue
                        assert a[:3]==b[:3]
                        p=place[off[a[0]]+a[2]]
                        assert b[3:]==(tuple(int(v) for v in p) if p[0]>=0 else a[3:])
                        if col<8:s["prefix_rows"]+=1
                        else:
                            s["frames"]+=1;s["placed"]+=int(p[0]>=0);s["episodes_started"]+=int(a[2]==0)
                previous=rg
                # Restore the guided stream at an arbitrary mid-episode point in each phase.
                if j==20:
                    restored=make(FT2.GuidedStreams,place=place);restored.load_state(copy.deepcopy(guided.state()))
                    assert restored.next(steps)==copy_next(guided,steps)
            if steps==256:s["phase_transition_checked"]=True
        s["whole_queue_pass_crossed"]=s["frames"]>int(off[-1])
        s["placed_share"]=s["placed"]/s["frames"]
        report["streams"]=s
    finally:D.gather=orig_gather

    originals=(TR.p1,TR.run_provenance,D.Streams,sys.argv)
    calls=[]
    try:
        TR.p1=lambda *a,**kw:calls.append({"cfg":a[0],"seed":a[1]})
        with tempfile.TemporaryDirectory(dir=HERE) as td:
            root=Path(td)
            # A current-source marker deliberately differs from the historical control's provenance.
            altered=copy.deepcopy(prov);altered["source_sha256"]["saccade/model.py"]="different-from-historical-control"
            TR.run_provenance=lambda cfg:altered
            sys.argv=["train_guided",str(root/"different_recipe"),"--updates","0"]
            L.main()
            report["first_launch_different_baseline_recipe_accepted"]=len(calls)==1
            # The sidecar rejects changing the arm, but its absence is treated as a new run even with latest.pt.
            TR.run_provenance=originals[1]
            out=root/"existing_checkpoint";out.mkdir();(out/"latest.pt").symlink_to(ROOT/"artifacts/saccade_m0/p1_world1/ckpt_10.pt")
            sys.argv=["train_guided",str(out),"--updates","0"]
            L.main()
            report["existing_checkpoint_without_identity_reaches_trainer"]=(out/"identity.json").exists() and len(calls)==2
            sys.argv=["train_guided",str(out),"--updates","0","--unguided"]
            try:L.main();report["changed_arm_rejected"]=False
            except AssertionError:report["changed_arm_rejected"]=True
    finally:TR.p1,TR.run_provenance,D.Streams,sys.argv=originals

    ck=torch.load(ROOT/"artifacts/saccade_m0/p1_world1/ckpt_10.pt",weights_only=False,map_location="cpu")
    TR.validate_resume(ck,cfg,1,prov)
    report["canonical_validator_accepts_random_checkpoint_for_guided_recipe"]=True

    # Deterministic counterexample to interpreting independent predictive mass on observed negatives as false.
    observed=np.r_[np.ones(10),np.zeros(90)];pred=np.full(100,.1)
    report["perfect_bernoulli_metric_counterexample"]={"true_probability":.1,"predicted_probability":.1,
        "mass_on_observed_negative_fraction":float(pred[observed==0].sum()/pred.sum())}
    lab=dict(np.load(ROOT/"artifacts/eda/s0/s0_dev_labels.npz"));o=np.r_[0,np.cumsum(lab["ep_T"]+1)]
    unlock=np.concatenate([((lab["s_ach"][a+1:b]>0)&(lab["s_ach"][a:b-1]==0)).any(1) for a,b in zip(o[:-1],o[1:])])
    reward=lab["t_reward"]
    report["reward_threshold_vs_unlock"]={"transitions":len(reward),"unlocks":int(unlock.sum()),
        "reward_above_point5":int((reward>.5).sum()),"unlock_below_threshold":int((unlock&(reward<=.5)).sum()),
        "nonunlock_above_threshold":int((~unlock&(reward>.5)).sum())}
    report["sources_sha256"]={str(p.relative_to(ROOT)):TR.file_sha256(p) for p in
        (Path(L.__file__),Path(FT2.__file__),Path(M05.__file__),ROOT/"saccade/train.py",ROOT/"artifacts/experiments/20261030_actor_interface/interface.py")}
    (HERE/"cpu_checks.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


def copy_next(stream,steps):
    state=copy.deepcopy(stream.state())
    try:return stream.next(steps)
    finally:stream.load_state(state)


if __name__=="__main__":main()
