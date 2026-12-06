"""Count first-motion labels in the optimizer's actual branch store."""
from collections import Counter
import importlib
import json

from saccade import data as D

from .pairing import A,V3

PACK=importlib.import_module("artifacts.experiments.20261205_pacman_v3_data.pack")
V3_TRAIN=importlib.import_module("artifacts.experiments.20261206_ap1_pacman_v3.train")
store=V3_TRAIN.BRANCHES


def main():
    cfg={"data":{"corpus":store,"monitor_fraction":0}}
    episodes=D.load_split(cfg)["train"]
    identities={(x["source_episode"],x["source_first_fork_frame"])
                for ep in episodes for x in [D.episode_fields(ep)]}
    rows=[r for _,r in PACK.accepted("train")[0] if (r["key"],r["frame"]) in identities]
    assert len(rows)==len(identities)==1000 and len(episodes)==5000
    summaries={}
    for r in rows:
        pivot=r["pivot"]
        branches=r["branches"]
        reference=branches["straight"]
        turn_command=branches["turn"]["keys"][pivot]
        straight_direction=reference["states"][pivot][6]
        turn_direction=branches["turn"]["states"][pivot][6]
        assert turn_direction!=straight_direction
        for name,b in branches.items():
            s=summaries.setdefault(name,Counter())
            d=b["states"][pivot][6]
            s["turn_heading" if d==turn_direction else ("straight_heading" if d==straight_direction else "other_heading")]+=1
            s["turn_command"]+=b["keys"][pivot]==turn_command
            s["same_predecision_history"]+=b["states"][:pivot]==reference["states"][:pivot] and b["keys"][:pivot]==reference["keys"][:pivot]
            if b["states"][:pivot]==reference["states"][:pivot]:
                s["same_observed_states_before_pivot"]+=1
    out={"roots":len(rows),"episodes":len(episodes),"arms":{k:dict(v) for k,v in summaries.items()}}
    (A/"branch_balance.json").write_text(json.dumps(out,indent=2)+"\n")
    print(json.dumps(out,indent=2))


if __name__=="__main__":
    main()
