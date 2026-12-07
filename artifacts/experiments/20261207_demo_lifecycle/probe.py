"""Audit native death, restart, and game-over cues at engine-labeled contact roots."""
import argparse
import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from saccade import data as D

P=importlib.import_module("artifacts.experiments.20261207_demo_rollout_stability.proposals")
S=importlib.import_module("artifacts.experiments.20261207_demo_rollout_stability.study")
PH=importlib.import_module("artifacts.experiments.20261207_demo_rollout_stability.phase_rank")
DEMO=S.DEMO
RUN=Path(__file__).resolve().parent/"run"
EXPECTED={"death":2,"early":0,"ready":1,"terminal":4,"frightened":0}


def cases(episodes,n):
    pool={k:[] for k in EXPECTED}
    rng=np.random.default_rng(2017369)
    for i in rng.permutation(len(episodes)):
        episode=episodes[i]
        f=D.episode_fields(episode)
        phase=np.asarray(f["game_state"])
        ix=np.arange(len(phase))
        prev=np.r_[phase[0],phase[:-1]]
        death=ix[(prev==0)&(phase==2)&(ix>=50)]
        early=death[(phase[death-2]==0)&(phase[death-3]==0)]-2
        reward=np.r_[0,np.asarray(f["rewards"])]
        candidates={"death":death,"early":early,"ready":ix[(prev==2)&(phase==1)],
                    "terminal":ix[phase==4], "frightened":ix[(prev==0)&(phase==0)&np.isin(reward,[200,400,800,1600])]}
        for k,v in candidates.items():
            v=v[(v>=48)&(v<=episode.T)]
            if len(v) and len(pool[k])<n:
                pool[k].append((int(i),int(rng.choice(v))))
        if all(len(v)==n for v in pool.values()):
            break
    return pool


@torch.inference_mode()
def read(reader, p):
    z=S.TRACK.mapped(reader,p.detach().float().cpu())
    _,_,logits=reader.heads(z)
    phase,life=logits[:,:6].softmax(-1),logits[:,6:].softmax(-1)
    return phase.tolist(),life.tolist()


@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort-size",type=int,default=24)
    parser.add_argument("--draws",type=int,default=2)
    args=parser.parse_args()
    RUN.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    model,cfg=DEMO.AUDIT.V4.load(DEMO.STOP,torch.device("cuda"))
    episodes=D.load_split(cfg)["dev"]
    reader=P.PLAY.load_reader(DEMO.FULL_READER)
    pri=PH.PhaseRead()
    data={}
    n,control,rho=S.MODES["constrained"]
    for kind,rows in cases(episodes,args.cohort_size).items():
        data[kind]=[]
        for i,t in rows:
            e=episodes[i]; f=D.episode_fields(e)
            key=int(f["actions_taken"][t-1]); actual=int(f["game_state"][t]); lives=int(f["lives"][t])
            prevlife=int(f["lives"][t-1]); stop=bool(f["terminated"][t-1]); reward=float(f["rewards"][t-1])
            rgb=D.frames_of(e,t-1,t)
            native_p=model.perception.periphery(torch.from_numpy(rgb).cuda())[0]
            real,real_lives=read(reader,native_p)
            preds=[]
            for seed in (950171,981081)[:args.draws]:
                world=P.Session(model,cfg,episodes,SimpleNamespace(episode=i,prefix=t,seed=seed+7*i+t),reader,n,control,rho,
                                dual=True,preserve_player=True)
                pool_info={}

                def capture(p,h,pick):
                    q,life=read(reader,p)
                    with torch.autocast(h.device.type,enabled=False):
                        hidden=pri.net(h.detach().cpu().float()).softmax(-1).tolist()
                    pool_info.update(phase=q,lives=life,hidden=hidden,pick=pick)

                world.proposals.observe_pool=capture
                out,_,_=world.advance(key)
                preds.append(dict(pool_info,ended=out.terminal,reward=out.reward))
            data[kind].append(dict(idx=i,episode=e.key,t=t,phase=actual,lives=lives,prior_lives=prevlife,ended=stop,reward=reward,
                                   real=real[-1],real_lives=real_lives[-1],prior=real[0],prior_read_lives=real_lives[0],preds=preds))
        (RUN/"contact-probe.json").write_text(json.dumps(data,indent=2)+"\n")
        report=summarize({kind:data[kind]})[kind]
        print(kind,report,flush=True)
    (RUN/"contact-summary.json").write_text(json.dumps(summarize(data),indent=2)+"\n")


def summarize(rows):
    result={}
    for mode, rr in rows.items():
        n=len(rr); y=EXPECTED[mode]
        m={"roots":n,"factual_phase":sum(int(np.argmax(r["real"])==y) for r in rr),
           "factual_lives":sum(int(np.argmax(r["real_lives"])==r["lives"]) for r in rr),
           "actual_life_losses":sum(int(r["prior_lives"]>r["lives"]) for r in rr),
           "sampled":0,"phase_correct":0,"hidden_correct":0,"any_phase":0,"any_hidden":0,
           "lives_correct":0,"died":0,"ended":0,"actual_ended":0}
        for r in rr:
            for out in r["preds"]:
                k=out["pick"]
                a=np.argmax(out["phase"],axis=1); b=np.argmax(out["hidden"],axis=1)
                m["sampled"]+=1
                m["phase_correct"]+=int(a[k]==y)
                m["hidden_correct"]+=int(b[k]==y)
                m["any_phase"]+=int(np.any(a==y)); m["any_hidden"]+=int(np.any(b==y))
                m["lives_correct"]+=int(np.argmax(out["lives"][k])==r["lives"])
                m["died"]+=int(a[k]==2)
                m["ended"]+=int(out["ended"]); m["actual_ended"]+=int(r["ended"])
        result[mode]=m
    return result


if __name__=="__main__":
    main()
