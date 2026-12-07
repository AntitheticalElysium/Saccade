"""Hold the world fixed and compare actual acquisition and actor readout on native rollouts."""
import importlib
import json
from collections import Counter
from types import SimpleNamespace

import numpy as np
import torch

from saccade import data as D

from .audit import RUN, STUDY, LIFE, audit
from .eye_preview import DeliberateEye
from .fine_cue import FineCue
from .identity import IdentityGuard, TRACK

P=importlib.import_module("artifacts.experiments.20261207_demo_rollout_stability.proposals")


def fixation_stats(fixes,actors):
    center=np.asarray(fixes); d=np.linalg.norm(np.diff(center,axis=0),axis=1)
    role={}
    for name in ("pacman","red","any_ghost"):
        n=hit=0
        for fix,r in zip(center,actors,strict=True):
            xy=[r["pac"]] if name=="pacman" else [r["ghosts"][0]] if name=="red" else r["ghosts"]
            actual=[(int(y//32),int(x//32)) for p in xy if p is not None for x,y in [p]]
            if actual:
                n+=1
                hit+=int(any(np.max(np.abs(fix-a))<=1 for a in actual))
        role[name]=[hit,n]
    return dict(switch_rate=float((d>0).mean()),distance=float(d.mean()),covers=role)


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    model,cfg=STUDY.DEMO.AUDIT.V4.load(STUDY.DEMO.STOP,torch.device("cuda"))
    eps=D.load_split(cfg)["dev"]
    i,start,seed=46,42,5359631
    e=eps[i]; f=D.episode_fields(e)
    keys=np.asarray(f["actions_taken"][start-1:start+383])
    reader=P.PLAY.load_reader(STUDY.DEMO.FULL_READER)
    sup=P.PLAY.Supplement(reader,STUDY.DEMO.OUT/"hidden-reader-480.pt")
    fine=FineCue()
    head,mean,std,temp,share=P.PLAY.OVERLAY.get_eye(STUDY.DEMO.STOP,None)
    result={}
    for mode in ("uniform","deliberate"):
        args=SimpleNamespace(episode=i,prefix=start,seed=seed,published_eye=mode=="deliberate")
        world=P.Session(model,cfg,eps,args,reader,8,.75,.96,dual=True,preserve_player=True,
                        eye=(head,mean,std,temp,1.) if args.published_eye else None)
        if args.published_eye:
            world.learned_eye=DeliberateEye(model,head,temp)
        p,h,g,gh,fixes,times,rew=[],[],[],[],[],[],[]
        def capture(coarse,hidden,glimpse,glimpse_hidden,fix):
            for a,x in ((p,coarse),(h,hidden),(g,glimpse),(gh,glimpse_hidden)):
                a.append(x.detach().float().cpu().numpy())
            fixes.append(fix.detach().cpu().numpy())
        world.proposals.observe_glimpse=capture
        for key in keys:
            obs,_,dt=world.advance(int(key)); times.append(dt); rew.append(obs.reward)
            if obs.terminal:
                break
        z,h,g,gh=map(np.stack,(p,h,g,gh))
        np.savez(RUN/f"actual-{mode}.npz",periphery=z,physical=h,glimpse=g,fine_hidden=gh,fixation=fixes,
                 rewards=rew,keys=keys[:len(z)],initial=world.initial_tokens.numpy())
        truth=[STUDY.DEMO.REFIT.P.pixels(img)[0] for img in D.frames_of(e,start,start+len(z)-1)]
        raw=[r for x in torch.from_numpy(z).split(24) for r in reader.read(x)]
        all_=TRACK.actor_choices(reader,z,sup,h)
        life,track=LIFE.Lifecycle(supplement=True),TRACK.ActorTracks()
        alternatives={"temporal":IdentityGuard(cautious=True),"fine":IdentityGuard(cautious=True)}
        base,reads=[],{k:[] for k in alternatives}; actions={k:Counter() for k in alternatives}
        for t,(r,possible) in enumerate(zip(raw,all_,strict=True)):
            x=torch.from_numpy(h[t]); state=track.step(sup.step(r,x),lambda:possible)
            state=life.update(state,x,world.terminal and t==len(z)-1)
            base.append(state)
            for name,q in alternatives.items():
                cue=(lambda:fine.read(torch.from_numpy(z[t]),x,torch.from_numpy(g[t]),torch.from_numpy(gh[t]),fixes[t])) if name=="fine" else None
                reads[name].append(q.apply(state,lambda:possible,cue))
                actions[name][q.status]+=1
        result[mode]={"frames":len(z),"end":world.terminal,"reward":float(sum(rew)),"median_ms":float(np.median(times[2:])*1e3),
                      "eye":fixation_stats(fixes,base),"readers":{k:audit(v,truth)[0] for k,v in {"current":base,**reads}.items()},
                      "overrides":{k:dict(v) for k,v in actions.items()}}
        print(mode,result[mode],flush=True)
        (RUN/"native-readout.json").write_text(json.dumps(result,indent=2,default=lambda x:x.item())+"\n")


if __name__=="__main__":
    main()
