"""Repeat the frozen comparison on a second world fork and untouched monitor episodes."""
import hashlib,json
from unittest.mock import patch
from saccade import data as D,model as M,train as T
from . import evaluate as E
from .panels import raw_labels
from .bank import install
from .train_arm import OUT,HIST,load
import numpy as np


def add_panel():
    plan=json.loads((OUT/'panels.json').read_text())
    if 'untouched' in plan['panels']:return
    excluded={j['key'] for p in plan['panels'].values() for j in p['items']}
    pos,_,off=raw_labels('monitor')
    candidates=[]
    for e in D.load_split(T.load_cfg())['monitor']:
        if e.key in excluded or e.T<512:continue
        n=min((e.T+1)//64*64,2048);first=off[e.shard,e.slot]
        count=len(np.unique(pos[first:first+n],axis=0))
        candidates.append(dict(key=e.key,length=n,unique=count))
    # Select by address count alone and lock IDs before seeing either model's outputs.
    cohort=sorted(candidates,key=lambda x:(-x['unique'],x['key']))[:16]
    assert len(cohort)>=4,len(cohort)
    plan['panels']['untouched']={'split':'monitor','items':cohort}
    temp=OUT/'panels.next.json'
    temp.write_text(json.dumps(plan,indent=2)+'\n');temp.replace(OUT/'panels.json')


def run():
    add_panel()
    cfg=T.load_cfg()
    alternate=HIST/'seed2/native/weights.pt'
    print(alternate,T.file_sha256(alternate),flush=True)
    def model(mode,*args):
        state=load(alternate)['model'];world=M.M0(cfg);world.load_state_dict(state)
        reference=M.Perception(cfg)
        reference.load_state_dict({k[len('perception.'):]:v for k,v in state.items() if k.startswith('perception.')})
        world=world.cuda().eval().requires_grad_(False)
        if mode!='ridge':install(world.denoiser.place,mode)
        return cfg,world,reference.cuda().eval().requires_grad_(False)
    original=E.fit
    with patch.object(E,'model_for',model),patch.object(E,'fit',lambda m,cf,ident:original(m,cf,'second_frozen_world')):
        for mode in ('ridge','orthogonal','mub','mub_min','balanced_min'):
            for panel in ('replicate','untouched'):
                E.evaluate(mode,2,panel,False)
if __name__=='__main__':
    import sys
    add_panel() if '--plan' in sys.argv else run()
