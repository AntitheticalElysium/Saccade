"""Bounded, common-noise ghost and lifecycle guards on completed Pac-Man continuations."""
import argparse
import importlib
import json
from pathlib import Path

import numpy as np
import torch

from saccade import data as D, train as T
from artifacts.pacman_display.readers import StateReader
from artifacts.pacman_display.world import load_world

from . import frozen as F

SHORT = importlib.import_module('artifacts.experiments.20261206_v3_result_audit.short_prefix')


def measure(model,cfg,episodes,reader,roots,length,seed):
    parts = {k:[] for k in ('missing','flicker','phase','factual_phase','fright','factual_fright','ready','factual_ready')}
    for j in range(0,len(roots),8):
        rows=roots[j:j+8]
        snap=[SHORT.warm_short(model,cfg,episodes,i,t,96) for i,t in rows]
        p,x,ready,factual_ready=F.replay(model,cfg,episodes,rows,snap,length,False,seed+j)
        a,b=F.readings(reader,p),F.readings(reader,x)
        parts['missing'].append((~a['named']&b['named']).sum((1,2))/b['named'].sum((1,2)).clip(1))
        if length>1:parts['flicker'].append((a['named'][:,1:]!=a['named'][:,:-1]).sum(-1).mean(1))
        for k in ('phase','frightened'):
            label='phase' if k=='phase' else 'fright'
            parts[label].append(a[k][:,0]);parts['factual_'+label].append(b[k][:,0])
        parts['ready'].append(ready[:,0]);parts['factual_ready'].append(factual_ready[:,0])
    return {k:np.concatenate(v).tolist() for k,v in parts.items() if v}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('arms',nargs='+',choices=('control','caer','caer_paper'))
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    torch.set_num_threads(2)
    F.FIRST.P.DIAG.DEV=F.CPU
    reader=StateReader(F.READER)
    roots=json.loads((F.HERE/'run/frozen_v2.json').read_text())['open_starts'][:16]
    report={}
    for arm in a.arms:
        cp=F.EXP/f'20261206_steering_culprit/run/pilot_{arm}/pilot_{arm}.pt'
        model,cfg=load_world(cp,F.CPU)
        eps=D.load_split(cfg)['dev']
        groups=F.groups(eps)
        choices={'active':roots,'ready':groups['ready'][:16], 'energizer':groups['energizer'][:16], 'play':groups['play'][:16]}
        report[arm]={'world_sha256':T.file_sha256(cp),'roots':choices,
                     'cohorts':{k:measure(model,cfg,eps,reader,rows,16 if k=='active' else 1,26680+51*i)
                                for i,(k,rows) in enumerate(choices.items())}}
        a.out.write_text(json.dumps(report,indent=2)+'\n')
        print(arm,{k:{x:round(float(np.mean(y)),3) for x,y in v.items() if x in ('missing','flicker','ready','factual_ready')}
                   for k,v in report[arm]['cohorts'].items()},flush=True)


if __name__=='__main__':
    main()
