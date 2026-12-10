"""Compare visible frightened onsets and offsets with matched ordinary play."""
import json

import numpy as np
import torch

from saccade import data as D
from artifacts.pacman_display.readers import StateReader
from artifacts.pacman_display.world import load_world

from .frozen_probes import CPU,F,HERE,SHORT,samples


def visible(frames):
    j=F.FIRST.P.DIAG.J
    return np.asarray([bool(j.blobs(j.near(x[24:272,j.PAD:j.PAD+224],j.COLOURS['scared'],40),30)) for x in frames])


def select(episodes):
    rng=np.random.default_rng(30141)
    choices={k:[] for k in ('onset','offset','ordinary')}
    for i in rng.permutation(len(episodes)):
        episode=episodes[i]
        fields=D.episode_fields(episode)
        state=fields['game_state'].numpy()
        reward=np.r_[0,fields['rewards'].numpy()]
        triggers=np.flatnonzero((reward%100==50)&(state==0))
        triggers=triggers[(triggers>=115)&(triggers<len(state)-12)]
        possible={'onset':[],'offset':[]}
        if len(choices['onset'])<24 or len(choices['offset'])<24:
            for t in rng.permutation(triggers)[:3]:
                start=int(t)-5
                s=visible(D.frames_of(episode,start,min(int(t)+60,episode.T)))
                for local in range(4,len(s)-4):
                    q=start+local
                    if not (state[q-4:q+4]==0).all():continue
                    prev,after=s[local-4:local],s[local:local+4]
                    if not prev.any() and after.all() and abs(q-t)<=3:possible['onset'].append(q)
                    if prev.all() and not after.any() and q>t:possible['offset'].append(q)
                if all(possible[k] or len(choices[k])>=24 for k in possible):break
        for label,rows in possible.items():
            if rows and len(choices[label])<24:choices[label].append((int(i),int(rng.choice(rows))))
        if len(choices['ordinary'])<24:
            times=np.arange(110,len(state)-5,9)
            for q in rng.permutation(times)[:25]:
                q=int(q)
                if not (state[q-12:q+4]==0).all():continue
                if np.any((reward[q-70:q+4]%100)==50):continue
                if not visible(D.frames_of(episode,q-12,q+3)).any():
                    choices['ordinary'].append((int(i),q));break
        if all(len(v)>=24 for v in choices.values()):break
    return choices


@torch.inference_mode()
def main():
    torch.set_num_threads(3)
    reader=StateReader(F.READER)
    model,cfg=load_world(F.V2,CPU,reader.world_sha256)
    episodes=D.load_split(cfg)['dev']
    report={}
    for cohort,rows in select(episodes).items():
        real=[];predict=[]
        for j in range(0,len(rows),8):
            group=rows[j:j+8]
            warm=[SHORT.warm_short(model,cfg,episodes,i,t,96) for i,t in group]
            commands=[int(D.episode_fields(episodes[i])['actions_taken'][t-1]) for i,t in group]
            rgb=np.stack([D.frames_of(episodes[i],t,t)[0] for i,t in group])
            p=model.perception.periphery(torch.from_numpy(rgb))[0]
            real.extend((F.readings(reader,p[:,None])['frightened'][:,0]>0).tolist())
            z=samples(model,cfg,warm,commands,30145+j)
            predict.extend((F.readings(reader,z[:,None])['frightened'][:,0]>0).tolist())
        report[cohort]={'roots':rows,'factual_frightened':sum(real),'predicted_frightened':sum(predict),
                        'factual':real,'sampled':predict}
        print(cohort,len(rows),sum(real),sum(predict),flush=True)
        (HERE/'run/frightened.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
