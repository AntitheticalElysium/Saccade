"""Score the action and measure whether a correct proposal was available."""
import argparse
import importlib
import json
from pathlib import Path

import numpy as np
import torch

from saccade import data as D, train as T

from .motion_rank import DEMO, RUN
from .proposals import PLAY, Judge, Proposals
from .study import MODES, MARGINS, LIFECYCLE, GUIDANCE, DUAL, TRACK

P4=importlib.import_module("artifacts.experiments.20261206_ap1_pacman_v4.panel_v4")


@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("modes",nargs="+",choices=MODES)
    parser.add_argument("--roots",type=int,default=100)
    parser.add_argument("--draws",type=int,default=2)
    parser.add_argument("--checkpoint",type=Path,default=DEMO.STOP)
    parser.add_argument("--reader",type=Path,default=DEMO.FULL_READER)
    parser.add_argument("--hidden-reader",type=Path,default=DEMO.OUT/"hidden-reader-480.pt")
    parser.add_argument("--phase-reader",type=Path)
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    torch.set_num_threads(2)
    device=torch.device("cuda")
    model,cfg=DEMO.AUDIT.V4.load(args.checkpoint,device)
    eps=D.load_split(cfg)["dev"]
    reader=PLAY.load_reader(args.reader)
    if reader.world_sha256 != T.file_sha256(args.checkpoint):
        raise ValueError("The display reader belongs to another checkpoint")
    panel=json.loads((P4.PANEL.HERE/"run/sealed_v4_dev.json").read_text())
    panel["trials"]=panel["trials"][:args.roots]
    draws=(26641,26643)[:args.draws]
    result={k:{a:[] for a in P4.PANEL.ARMS} for k in args.modes}
    candidates={k:{a:[] for a in P4.PANEL.ARMS} for k in args.modes}
    judge={k:Judge(reader,args.hidden_reader,device,MODES[k][1],MARGINS.get(k,0.),LIFECYCLE.get(k,0.),
                   k in DUAL,k=="constrained",args.phase_reader)
           if MODES[k][0]>1 else None for k in args.modes}
    for j,row in enumerate(panel["trials"]):
        i,p=row["source_index"],row["frame"]
        base=PLAY.Session(model,cfg,eps,i,p,22759+j)
        for a in P4.PANEL.ARMS:
            action=row["branches"][a]["keys"][0]
            key=torch.full((1,1),action,dtype=torch.long,device=device)
            fix=torch.full((1,1,2),4,dtype=torch.long,device=device)
            with T.autocast(device,cfg):
                belief,_=model.belief(model.belief.tokens(*base.pending,key),base.carry)
                memory=model.belief.memory(belief[:,-1:]),base.noisy_record[:,None]
            for mode in args.modes:
                n,_,rho=MODES[mode]
                branch, alternatives=[],[]
                for seed in draws:
                    scorer=judge[mode]
                    if scorer is not None:
                        scorer.begin(base.initial_tokens.to(device))
                    sampler=Proposals(scorer,max(n,1),device,seed+j,rho,GUIDANCE.get(mode,0.))
                    sampler.command=action

                    def observe(p, index):
                        with torch.autocast(device.type,enabled=False):
                            z=TRACK.mapped(reader,p.float().cpu())
                            xy,present=reader.player.read(z)
                            xy=xy.masked_fill((present<reader.player_threshold)[:,None],float("nan")).numpy()
                        branch.append(xy[index]); alternatives.append(xy)

                    sampler.observe=observe
                    gen=torch.Generator(device=device).manual_seed(seed+j)
                    with T.autocast(device,cfg):
                        sampler.sample(model.denoiser,base.shapes,key,memory,fix,base.cache,cfg,gen)
                result[mode][a].append(branch); candidates[mode][a].append(alternatives)
        if (j+1)%10==0:
            print(j+1,flush=True)
    anchor,actual=P4.PANEL.SCORE.starts_and_targets(panel,P4.PANEL.ARMS)
    records={}
    for mode in args.modes:
        successes,possible={},{}
        for a in P4.PANEL.ARMS:
            xy=np.asarray(result[mode][a]); all_xy=np.asarray(candidates[mode][a])
            target=P4.PANEL.SCORE.delta(actual[a][:,0,:2],anchor)
            def good(values,origin,expected):
                d=P4.PANEL.SCORE.delta(values,origin)
                return np.isfinite(d).all(-1)&(P4.PANEL.SCORE.norm(d)>=1.5)&(P4.PANEL.SCORE.aim(d,expected)>=.85)
            successes[a]=good(xy,anchor[:,None],target[:,None])
            possible[a]=good(all_xy,anchor[:,None,None],target[:,None,None]).any(-1)
        records[mode]=dict(turn=int(successes["turn"].sum()),straight=int(successes["straight"].sum()),
                           both=int((successes["turn"]&successes["straight"]).sum()),
                           oracle_turn=int(possible["turn"].sum()),oracle_straight=int(possible["straight"].sum()),
                           oracle_both=int((possible["turn"]&possible["straight"]).sum()),n=len(anchor)*len(draws))
    out=args.output or RUN/("keys-"+"-".join(args.modes)+".json")
    out.write_text(json.dumps(records,indent=2)+"\n")
    print(records,flush=True)


if __name__=="__main__":
    main()
