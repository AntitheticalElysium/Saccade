"""Test the effect of clipping away the death onset on the same READY target."""
import json

import numpy as np
import torch

from saccade import data as D
from artifacts.pacman_display.readers import StateReader
from artifacts.pacman_display.world import load_world

from .frozen_probes import CPU,F,HERE,SHORT,phase_probability,samples


def paired(a,b,draws):
    difference=(a-b).mean(1)
    return [float(difference.mean()),*np.quantile(difference[draws].mean(1),(.025,.975)).tolist()]


@torch.inference_mode()
def main():
    torch.set_num_threads(3)
    reader=StateReader(F.READER)
    model,cfg=load_world(F.V2,CPU,reader.world_sha256)
    episodes=D.load_split(cfg)['dev']
    pairs=json.loads((HERE/'run/frozen_probes.json').read_text())['clock']['roots']
    values={k:[] for k in ('tail16','tail32','full96','tail_with_full_belief','full_with_tail_belief')}
    last_actions=[]
    for j in range(0,len(pairs),8):
        rows=pairs[j:j+8]
        warm={n:[SHORT.warm_short(model,cfg,episodes,i,t,n) for i,t in rows] for n in (16,32,96)}
        actions=[]
        for i,t in rows:
            a=D.episode_fields(episodes[i])['actions_taken']
            actions.append(int(a[t-1]));last_actions.append(bool(a[t-1]==a[t-9]))
        def replace_belief(base,donor):
            return [(*x[:2],y[2],*x[3:]) for x,y in zip(warm[base],warm[donor])]
        arms={'tail16':warm[16],'tail32':warm[32],'full96':warm[96],
              'tail_with_full_belief':replace_belief(16,96),'full_with_tail_belief':replace_belief(96,16)}
        for name,contexts in arms.items():
            values[name].extend(np.stack([phase_probability(reader,samples(model,cfg,contexts,actions,29022+j+100*d))
                                          for d in range(2)],1).tolist())
    raw={k:np.asarray(x) for k,x in values.items()}
    reference=np.asarray(json.loads((HERE/'run/frozen_probes.json').read_text())['clock']['probabilities']['late'])
    np.testing.assert_allclose(raw['full96'],reference,rtol=0,atol=2e-5)
    draws=np.random.default_rng(29291).integers(len(pairs),size=(8000,len(pairs)))
    summaries={name:dict(mean=float(q.mean()),above_half=int((q>.5).sum()),delta_vs_full=paired(q,raw['full96'],draws))
               for name,q in raw.items()}
    summaries['swap_deltas']={
        'full_belief_into_tail':paired(raw['tail_with_full_belief'],raw['tail16'],draws),
        'tail_belief_into_full':paired(raw['full_with_tail_belief'],raw['full96'],draws)}
    data=dict(roots=len(pairs),same_latest_past_action_eight_earlier=sum(last_actions),groups=summaries,probabilities=values)
    (HERE/'run/clock_history.json').write_text(json.dumps(data,indent=2)+'\n')
    print(json.dumps(summaries,indent=2),flush=True)


if __name__=='__main__':main()
