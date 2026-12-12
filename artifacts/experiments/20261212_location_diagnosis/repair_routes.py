"""Check physically correct archived donors on the exact causal repaired tapes used for RGB."""
import json
import numpy as np
import torch
from saccade import data as D,train as T,model as M
from .crossed import OUT,PARENT,E,router_with_time
from .route_audit import panels,OFF

@torch.no_grad()
def main():
    torch.set_num_threads(2);cfg=T.load_cfg();w=M.M0(cfg);T.set_location(w,cfg);route=router_with_time()
    pos,v,offset=panels.raw_labels('monitor');eps={e.key:e for e in D.load_split(cfg)['monitor']}
    items=json.load(open(PARENT/'panels.json'))['panels']['replicate']['items'];report=[]
    with np.load(OUT/'repair_poses.npz') as z:
        for item in items:
            e=eps[item['key']];n=item['length'];o=offset[e.shard,e.slot];actual=pos[o:o+n].astype(int)
            facts=panels.facts(actual,v[o:o+n]);sel=np.arange(n-249,n,16);times=torch.tensor(sel)[None];u=torch.ones_like(times)
            for name,path in [('clean',actual-actual[0]),('drop',E.distorted(actual,e.key)),('prior',z['prior_'+e.key]),('observed',z['observed_'+e.key])]:
                p=torch.tensor(path);seen=torch.cat([torch.ones(n,1,dtype=torch.long),torch.arange(n)[:,None],p],1)[None]
                _,a=route(w.denoiser.place,seen,u,times,p[sel][None],torch.ones_like(u,dtype=torch.bool))
                nr=right=0
                if a is not None:
                    t=sel[a.time.numpy()];dst=a.dst.numpy();src=a.src.numpy();old=a.first_time[a.group].numpy()
                    ids=np.flatnonzero((src<63)&(dst<63));ids=ids[facts['archive'][t[ids],dst[ids]]]
                    nr=len(ids);right=int(((actual[t[ids]]+OFF[dst[ids]])==(actual[old[ids]]+OFF[src[ids]])).all(1).sum())
                report.append(dict(ep=e.key,mode=name,eligible=int(facts['archive'][sel].sum()),routed=nr,right=right))
    (OUT/'repair_routes.json').write_text(json.dumps(report,indent=1)+'\n')
if __name__=='__main__':main()
