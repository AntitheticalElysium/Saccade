"""Separate visible death and game-over generation from the continuation head."""
import json

import numpy as np
import torch

from saccade import data as D, model as M
from artifacts.pacman_display.readers import StateReader
from artifacts.pacman_display.world import load_world

from .frozen_probes import CPU,F,HERE,SHORT,phase_probability,samples


def select(episodes):
    rng=np.random.default_rng(29906)
    result={k:[] for k in ('visible_death','pre_terminal','terminal')}
    for i in rng.permutation(len(episodes)):
        s=D.episode_fields(episodes[i])['game_state'].numpy()
        deaths=np.flatnonzero((s[:-1]==0)&(s[1:]==2))+1
        deaths=[int(t)+5 for t in deaths if t>=110 and t+5<len(s) and s[t+5]==2]
        if deaths and len(result['visible_death'])<24:result['visible_death'].append((int(i),int(rng.choice(deaths))))
        n=np.flatnonzero((s[:-1]==2)&(s[1:]==4))+1
        if len(n) and n[0]>=117 and (s[n[0]-10:n[0]]==2).all() and len(result['terminal'])<24:
            result['terminal'].append((int(i),int(n[0])))
            result['pre_terminal'].append((int(i),int(n[0]-4)))
        if all(len(v)>=24 for v in result.values()): break
    return result


@torch.inference_mode()
def measure(model,cfg,episodes,reader,rows,seed):
    result={k:[] for k in ('phase_factual','phase_sampled','done_on_factual','done_on_sampled','done_from_native_reward')}
    for j in range(0,len(rows),8):
        part=rows[j:j+8]
        warm=[SHORT.warm_short(model,cfg,episodes,i,t,96) for i,t in part]
        cache,_,belief,record,_,shapes=F.FIRST.P.stack_snaps(warm)
        frames=torch.from_numpy(np.stack([D.frames_of(episodes[i],t,t)[0] for i,t in part]))[:,None]
        actions=torch.tensor([int(D.episode_fields(episodes[i])['actions_taken'][t-1]) for i,t in part])[:,None]
        real_reward=torch.tensor([float(D.episode_fields(episodes[i])['rewards'][t-1]) for i,t in part])
        look=torch.full((len(part),1,2),4,dtype=torch.long)
        real=model.perception(frames,look)
        rng=torch.Generator().manual_seed(seed+j)
        draw=M.sample(model.denoiser,shapes,actions,(model.belief.memory(belief),record[:,None]),look,cache,cfg,rng)
        for tag,parts in (('factual',real.parts()),('sampled',draw)):
            phase=reader.heads.status(parts[0][:,0].flatten(1))[:,:6].argmax(-1)
            result[f'phase_{tag}'].extend(phase.tolist())
            _,states=model.record.scan(model.record.input(*parts[:2],look),torch.zeros(len(part),1,dtype=torch.bool),record)
            embedding=model.belief.percept_embed(M.Percept(*parts,look),states)
            h=model.outcome.features(belief[:,0],embedding[:,0])
            result[f'done_on_{tag}'].extend(model.outcome.cont_logit(h,real_reward).neg().sigmoid().tolist())
            if tag=='sampled':
                guessed=model.outcome.sample_reward(h,rng)
                result['done_from_native_reward'].extend(model.outcome.cont_logit(h,guessed).neg().sigmoid().tolist())
    return result


@torch.inference_mode()
def ready_curve(model,cfg,episodes,reader):
    pairs=json.loads((HERE/'run/frozen_probes.json').read_text())['clock']['roots'][:16]
    report={}
    for shift in (-8,-4,-1,0,1,4):
        for length in ((16,96) if shift==-8 else (96,)):
            keys=[]; truth=[]
            roots=[(i,t+shift) for i,t in pairs]
            for j in range(0,len(roots),8):
                rows=roots[j:j+8]
                w=[SHORT.warm_short(model,cfg,episodes,i,t,length) for i,t in rows]
                a=[int(D.episode_fields(episodes[i])['actions_taken'][t-1]) for i,t in rows]
                p=samples(model,cfg,w,a,301160+j)
                keys.extend(phase_probability(reader,p).tolist())
                truth.extend(int(D.episode_fields(episodes[i])['game_state'][t]) for i,t in rows)
            report[f'{shift:+d}_{length}']={'mean':float(np.mean(keys)),'above_half':sum(x>.5 for x in keys),
                                        'factual_ready':sum(x==1 for x in truth),'probabilities':keys}
    return report


def main():
    torch.set_num_threads(3)
    reader=StateReader(F.READER)
    model,cfg=load_world(F.V2,CPU,reader.world_sha256)
    episodes=D.load_split(cfg)['dev']
    report={}
    for j,(name,rows) in enumerate(select(episodes).items()):
        obs=measure(model,cfg,episodes,reader,rows,29916+j)
        report[name]=dict(roots=rows,values=obs)
        phase=2 if name!='terminal' else 4
        print(name,len(rows),{k:sum(v==phase for v in obs[k]) for k in ('phase_factual','phase_sampled')},
              {k:round(float(np.mean(obs[k])),4) for k in obs if k.startswith('done')},flush=True)
        (HERE/'run/events_visible.json').write_text(json.dumps(report,indent=2)+'\n')
    curve=ready_curve(model,cfg,episodes,reader)
    (HERE/'run/ready_curve.json').write_text(json.dumps(curve,indent=2)+'\n')
    print('ready curve',{k:round(v['mean'],3) for k,v in curve.items()},flush=True)


if __name__=='__main__':main()
