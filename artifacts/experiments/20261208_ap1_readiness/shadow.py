"""Short real-trainer preflight of the look-token eye on Craftax AP1."""
import argparse
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

import torch
import yaml

from saccade import predictive_eye as PE, train as TR

LOOK = import_module("artifacts.experiments.20261207_ap1p4_joint_look.look")
JOINT = import_module("artifacts.experiments.20261207_eye_outcome_credit.teacher")
HERE = Path(__file__).resolve().parent
RECIPE = HERE.parent/"20261205_ap1_canonical_preflight/shadow_candidate.yaml"
native_provenance = TR.run_provenance


def provenance(cfg):
    record = native_provenance(cfg)
    for file in (__file__, LOOK.__file__, JOINT.__file__, RECIPE):
        path = Path(file).resolve()
        record["source_sha256"][str(path.relative_to(TR.ROOT))] = TR.file_sha256(path)
    return record


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("updates",type=int,choices=(1,2))
    args=parser.parse_args()
    torch.set_num_threads(2)
    cfg=yaml.safe_load(RECIPE.read_text())
    cfg["p1"]["frames"]=6144
    cfg["p1"]["checkpoint_every_fraction"]=1/6
    cfg["p1"]["monitor"]["windows"]=2
    cfg["optimizer"]["warmup_frames"]=512
    cfg["fixation"]["predictive_eye"].update(label_after_frames=0,release_after_frames=0,label_interval=1024,
                                            sites=4,bootstrap_sites=4,replay_sites=24,bootstrap_steps=3,head_steps=2)
    out=HERE/"run"/"shadow"
    with patch.object(PE,"Head",LOOK.LookHead),patch.object(PE,"select_sites",JOINT.sites), \
            patch.object(TR,"run_provenance",provenance):
        TR.p1(cfg,19,out,updates=args.updates,steps=64,n_episodes=48,log_every=1)
    checkpoint=torch.load(out/"latest.pt",map_location="cpu",weights_only=False,mmap=True)
    state=checkpoint["fixation_controller"]
    assert state["initialized"] and state["labelled"]>=4 and state["rung"]==0
    assert checkpoint["state"]["update"]==args.updates
    print("joint look candidate replayed",args.updates,"labels",state["labelled"],"rung",state["rung"],flush=True)


if __name__=="__main__":
    main()
