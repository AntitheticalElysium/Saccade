"""Distinguish route disagreement, exact-tag misses and bank arithmetic on matched hidden writes."""
import json
import numpy as np
import torch
from unittest.mock import patch
from . import table_parity as T
from .panel import OUT,load_world
from .stream import fixtures
from saccade import model as M
from .route_tags import enable,phase_tag

@torch.no_grad()
def main(stable=False):
    _,m=load_world();mem=m.denoiser.place
    if stable:enable(mem)
    n,N,P=2,128,8
    pos,_=fixtures(mem,n,N,'ordinary')
    uid=torch.arange(1,n+1,device='cuda')[:,None]
    streamseen=torch.empty(n,0,4,device='cuda',dtype=torch.long)
    counter={'route_diff':0,'routed_or_other':0,'all':0,'write_donor_tag_missing':0,'donors':0,'different_phase':0}
    mapped={}
    def decode(sup,a,time):
        ids=np.full((n,82),None,dtype=object)
        if a is not None:
            tags=getattr(a,'source_tag',a.g_phase)
            lane,at,src,dst,phase=[x.cpu().numpy() for x in (a.lane,a.time,a.src,a.dst,tags[a.group])]
            for l,t,u,v,p in zip(lane,at,src,dst,phase):
                if t==time:ids[l,v]=(int(u),p.tobytes())
        return ids
    for left in range(0,N,64):
        ti=torch.arange(left-P,left+64,device='cuda');ok=(ti>=0)[None].expand(n,-1)
        allseen=torch.cat((uid[:,None].expand(n,left+64,1),torch.arange(left+64,device='cuda')[None,:,None].expand(n,-1,1),pos[:,:left+64]),-1)
        sup,a=mem.route(allseen,torch.where(ok,uid,-1),ti[None].expand(n,-1),pos[:,ti.clamp_min(0)],ok)
        for t in range(left,left+64):
            now=pos[:,t:t+1];ts=torch.full_like(uid,t);valid=torch.ones_like(ts,dtype=torch.bool)
            s,b=mem.route(streamseen,uid,ts,now,valid)
            one=decode(s,b,0);many=decode(sup,a,P+t-left)
            for ij in np.ndindex(one.shape):
                if one[ij]!=many[ij]:counter['route_diff']+=1
                if one[ij] is not None or many[ij] is not None:counter['routed_or_other']+=1
                counter['all']+=1
            tag=lambda v:phase_tag(mem.location,v) if stable else mem.location.phase(v)
            wrote=tag(pos[:,:max(0,t-mem.window)]).cpu().numpy()
            if b is not None:
                for lane,lo,hi in b.bounds:
                    for donor in getattr(b,'source_tag',b.g_phase)[lo:hi].cpu().numpy():
                        counter['donors']+=1
                        if not (wrote[lane]==donor).all(-1).any():counter['write_donor_tag_missing']+=1
            counter['different_phase']+=int((tag(pos)[:,t]!=tag(now)[:,0]).any(-1).sum())
            streamseen=torch.cat((streamseen,torch.cat((uid[...,None],ts[...,None],now),-1)),1)
    (OUT/('route_stable.json' if stable else 'route_parity.json')).write_text(json.dumps(counter,indent=2)+'\n')
    print(counter)
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--stable',action='store_true');main(p.parse_args().stable)
