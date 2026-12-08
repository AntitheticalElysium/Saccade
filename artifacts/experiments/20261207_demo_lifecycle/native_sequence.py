"""Follow the frozen sampler after contact and check causal presentation on the same tape."""
import json
from types import SimpleNamespace

import numpy as np
import torch

from saccade import data as D

from .probe import DEMO, P, RUN, S
from .replay import displays, latency, stats


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    model,cfg=DEMO.AUDIT.V4.load(DEMO.STOP,torch.device("cuda"))
    episodes=D.load_split(cfg)["dev"]
    reader=P.PLAY.load_reader(DEMO.FULL_READER)
    roots=json.loads((RUN/"contact-probe.json").read_text())
    n,control,rho=S.MODES["constrained"]
    report={}
    for kind,limit in (("death",6),("frightened",3)):
        report[kind]=[]
        for row in roots[kind]:
            i,t=row["idx"],row["t"]
            episode=episodes[i]; f=D.episode_fields(episode)
            if t+65>=episode.T:
                continue
            world=P.Session(model,cfg,episodes,SimpleNamespace(episode=i,prefix=t,seed=950171+7*i+t),reader,n,control,rho,
                            dual=True,preserve_player=True)
            z,h,rewards=[world.initial_tokens.numpy()],[],[0.]
            for key in np.asarray(f["actions_taken"][t-1:t+63]):
                obs,_,_=world.advance(int(key))
                z.append(obs.periphery.numpy()); h.append(obs.physical.half().numpy()); rewards.append(obs.reward)
                if obs.terminal:
                    break
            # The displayed warm frame has no physical feature. A zero vector has no role while under normal play.
            physical=np.concatenate((np.zeros_like(h[:1]),np.stack(h)))
            p=np.stack(z)
            result={}
            reference=np.asarray(f["game_state"][t-1:t+len(p)-1])
            ready=np.flatnonzero(reference==1)
            for k,states in displays(reader,p,physical,world.terminal).items():
                result[k]=stats(states)
                result[k]["first_death_by8"]=latency(states,1,2)
                result[k]["ready_by8_after_reference"]=latency(states,int(ready[0]),1) if len(ready) else None
                result[k]["first_ready"]=next((a for a,d in enumerate(states[1:],1) if d["phase"]==1),None)
            dest=RUN/f"contact-{kind}-{len(report[kind])}.npz"
            np.savez(dest,periphery=p,physical=physical,rewards=rewards,reference=reference)
            item=dict(episode=episode.key,index=i,prefix=t,frames=len(p),end=world.terminal,level=int(f["level"][t-1]),
                      source_score=float(f["rewards"][:t-1].sum()),results=result)
            report[kind].append(item)
            print(kind,item,flush=True)
            if len(report[kind])>=limit:
                break
    (RUN/"native-contacts.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main()
