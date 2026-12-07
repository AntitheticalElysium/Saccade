"""Compare two phase readers on identical saved native rollouts."""
import argparse
import json

import numpy as np
import torch

from saccade import data as D

from .phase_rank import PhaseRead, PLAY, TRACK
from .motion_rank import DEMO, RUN


@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    a=parser.parse_args()
    torch.set_num_threads(2)
    net=PhaseRead()
    reader=PLAY.load_reader(DEMO.FULL_READER)
    chk=torch.load(DEMO.STOP,weights_only=False,mmap=True,map_location="cpu")
    eps=D.load_split(chk["cfg"])["dev"]
    file=RUN/a.run
    group=file.stem.split("-")[0]
    result={}
    for mode,rows in json.loads(file.read_text()).items():
        agg={k:np.zeros((6,6),int) for k in ("raw","hidden")}
        for row in rows:
            e=eps[row["index"]]; p=row["prefix"]; n=row["frames"]
            phase=D.episode_fields(e)["game_state"][p:p+n].numpy()
            with np.load(RUN/f"{group}-{mode}-{row['case']}.npz") as tape:
                z=torch.from_numpy(tape["periphery"])
                h=torch.from_numpy(tape["physical"])
            raw=torch.cat([reader.heads(TRACK.mapped(reader,part))[-1][:,:6].argmax(-1) for part in z.split(32)])
            hidden=net.classify(raw,h)
            for k,v in (("raw",raw),("hidden",hidden)):
                np.add.at(agg[k],(phase,v.numpy()),1)
        result[mode]={k:v.tolist() for k,v in agg.items()}
    (RUN/(file.stem+"-phase.json")).write_text(json.dumps(result,indent=2)+"\n")
    print(result,flush=True)


if __name__=="__main__":
    main()
