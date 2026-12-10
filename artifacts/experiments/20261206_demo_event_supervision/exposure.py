"""Count actual V4 event exposure per native optimizer update, without decoding pixels."""
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from saccade import data as D

HERE=Path(__file__).resolve().parent
EXP=HERE.parent
PROD=EXP/'20261206_pacman_production/run'
EVENTS=('open_junction_legal_turn_executed','death','ready_restart','ready_full_history','game_over',
        'fright_start','fright_end','fruit_eaten')


def full_clock(phase):
    state=np.asarray(phase)
    starts=np.flatnonzero((state[:-1]==0)&(state[1:]==2))+1
    ready=np.flatnonzero((state[:-1]==2)&(state[1:]==1))+1
    found=[]
    for t in ready:
        i=int(np.searchsorted(starts,t))-1
        if i>=0 and (state[starts[i]:t]==2).all():found.append(int(t))
    return found


def plan():
    rows=[]; tapes=[]
    with (PROD/'train_episodes.jsonl').open() as src:
        for i,line in enumerate(src):
            row=json.loads(line)
            n=len(row['phase'])
            x=np.zeros((n+1,len(EVENTS)),dtype=np.int16)
            times={**row['events'],'ready_full_history':full_clock(row['phase'])}
            for j,key in enumerate(EVENTS):
                inds=np.asarray(times.get(key,[]),dtype=int)
                np.add.at(x[:,j],inds+1,1)
            np.cumsum(x,axis=0,out=x)
            tapes.append(x)
            rows.append(D.Episode(0,i,n-1,row['key'],''))
    return rows,tapes


def simulate(rows,tapes):
    stream=D.Streams(rows,16,8,1)
    check=D.Streams(rows,16,8,1)
    seen=0; counts={64:[],256:[]}
    while seen<12_800_000:
        steps=64 if seen<6_400_000 else 256
        total=np.zeros(len(EVENTS),dtype=np.int32)
        for lane in range(16):
            rest=steps
            while rest:
                item,_=stream.cur[lane]
                start=stream.t[lane]; length=rows[item].T+1
                n=min(rest,length-start); end=start+n
                total+=tapes[item][end]-tapes[item][start]
                D.fixation_prior(stream.rng,(n,))
                if end==length:
                    stream.cur[lane]=stream._pull(); stream.t[lane]=0
                else:stream.t[lane]=end
                rest-=n
        seen+=16*steps
        if seen<=8192:
            with patch.object(D,'gather',return_value=None): check.next(steps)
            assert stream.cur==check.cur and stream.t==check.t and stream.rng.bit_generator.state==check.rng.bit_generator.state
        counts[steps].append(total)
    return seen,{k:np.stack(v) for k,v in counts.items()}


def main():
    rows,tapes=plan()
    seen,groups=simulate(rows,tapes)
    total=np.concatenate(list(groups.values())).sum(0)
    audit=json.loads((PROD/'training_audit.json').read_text())
    before=audit['actual_optimizer_exposures']
    assert seen==before['observations']
    for i,k in enumerate(EVENTS):
        if k!='ready_full_history':assert before['events'][k]==total[i],(k,total[i],before['events'][k])
    contrast=json.loads((EXP/'20261206_transition_contrast/run/pacman_effects.json').read_text())
    support={k:float(np.mean([r['first']['area'] for r in v])) for k,v in contrast.items()}
    use={'open_junction_legal_turn_executed':'turn','ready_restart':'ready','game_over':'terminal'}
    data={}
    for i,k in enumerate(EVENTS):
        physical=sum(int(t[-1,i]) for t in tapes)
        if k!='ready_full_history':assert physical==audit['physical_event_counts'][k],(k,physical)
        d={'physical':physical, 'emitted':int(total[i]),'frame_fraction':float(total[i]/seen),
           'per_update':{step:{'mean':float(v[:,i].mean()),'fraction_with_zero':float((v[:,i]==0).mean()),
                              'quantiles':np.quantile(v[:,i],[.1,.5,.9]).tolist()} for step,v in groups.items()}}
        if k in use:d['footprint_proxy']=float(support[use[k]]*total[i]/seen)
        data[k]=d
    out={'emitted_observations':seen,'batches':{s:len(x) for s,x in groups.items()},'event':data,
         'footprint_proxy_note':'V2 paired latent footprint times V4 event prevalence. This is not gradient share.'}
    (HERE/'run/exposure.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out,indent=2),flush=True)


if __name__=='__main__':main()
