"""Factor the trajectory used to choose a donor from the trajectory used to bind its payload."""
from importlib import import_module
from pathlib import Path
from types import MethodType
from unittest.mock import patch
import inspect,json,textwrap
import numpy as np
import torch
from saccade import model as M, data as D
E=import_module('artifacts.experiments.20261211_orthogonal_place.evaluate')
tag=import_module('artifacts.experiments.20261211_linear_capacity.route_tags').phase_tag
HERE=Path(__file__).resolve().parent
OUT=HERE/'run'
PARENT=E.OUT
PANEL='replicate'

def router_with_time():
    source=inspect.getsource(M.PlaceMemory.route)
    find='return supported, Aligned(rows[:, 0], rows[:, 1], rows[:, 2], rows[:, 3], group, bounds, key[:, 1],\n                                  loc.phase(rows[at, 5:7]))'
    assert source.count(find)==1
    source=source.replace(find,find.replace('return supported, Aligned','selection = Aligned')+'\n        selection.first_time=key[:,2]\n        return supported, selection')
    ns=dict(vars(M))
    exec(compile(textwrap.dedent(source),'<canonical router with occurrence IDs>','exec'),ns)
    return ns['route']

def run(writer,seed,weights,route,storage,evaluate=None,label="verified"):
    evaluate=evaluate or E.evaluate
    run_name=f'{label}-{writer}-{weights}-{seed}-{route}-{storage}'
    if (OUT/run_name/'eval'/f'{writer}_{seed}_{PANEL}_drift.npz').exists():return
    root=OUT/run_name;root.mkdir(exist_ok=True)
    (root/'panels.json').write_text((PARENT/'panels.json').read_text())
    source=router_with_time()
    data,index={},{}
    absolute,_,offset=E.raw_labels('monitor')
    original_model=E.model_for
    original_gather=D.gather
    def gather(games,recs,*args,**kwargs):
        nonlocal index
        index={lane:data[game.key] for lane,game in enumerate(games)}
        return original_gather(games,recs,*args,**kwargs)
    def traced(self,seen,uid,ts,pos,valid):
        # The evaluation batch has one episode per lane and keeps that episode for every chunk.
        alt=seen.clone();qp=pos.clone()
        for lane in range(len(pos)):
            valid_seen=seen[lane,:,0]>=0
            times=seen[lane,valid_seen,1]
            alt[lane,valid_seen,2:]=index[lane][route,times]
            qp[lane,valid[lane]]=index[lane][route,ts[lane,valid[lane]]]
        supported,a=source(self,alt,uid,ts,qp,valid)
        if a is not None:
            donor=torch.cat([index[lane][storage,a.first_time[lo:hi]] for lane,lo,hi in a.bounds])
            if route==storage:
                assert torch.equal(a.g_phase,self.location.phase(donor)), "same-trajectory donor changed"
            a.g_phase=self.location.phase(donor)
            a.source_tag=tag(self.location,donor)
        return supported,a
    def model(mode,train_seed,*args,**kwargs):
        with patch.object(E,"OUT",PARENT):
            cfg,m,ref=original_model(mode,train_seed,weights)
        m.denoiser.place.route=MethodType(traced,m.denoiser.place)
        return cfg,m,ref
    # Probe weights depend on the slow model alone. Reuse the trained and verified reader.
    basefit=E.fit
    def fit(m,cfg,identity):return basefit(m,cfg,f'{weights}_{seed}' if seed else 'initial')
    native_distorted=E.distorted
    def populate(p,key):return native_distorted(p,key) if storage else p-p[0]
    # Precompute both trajectories before installing the evaluator's storage override.
    plan=json.loads((root/'panels.json').read_text())['panels'][PANEL]
    cfg=E.T.load_cfg();lookup={ep.key:ep for ep in D.load_split(cfg)['monitor']}
    for item in plan['items']:
        e=lookup[item['key']];start=offset[e.shard,e.slot];p=absolute[start:start+e.T+1].astype(int)
        data[e.key]=torch.as_tensor(np.stack([p-p[0],native_distorted(p,e.key)]),device='cuda')
    with patch.object(E,'OUT',root),patch.object(E,'model_for',model),patch.object(E,'fit',fit),patch.object(E,'distorted',populate),patch.object(D,'gather',gather):
        evaluate(writer,seed,PANEL,True)
    print('finished',run_name,flush=True)

if __name__=='__main__':
    import sys
    writer,seed,weights,r,s=sys.argv[1:]
    run(writer,int(seed),weights,int(r),int(s))
