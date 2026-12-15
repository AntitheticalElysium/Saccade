"""Separate the bank arithmetic from batch-vs-stream rounding in the canonical router."""
import argparse
import json
import numpy as np
import torch
from unittest.mock import patch
from .panel import OUT,load_world
from .packed import install
from .packed_stream import PackedStream
from .direct import DirectStream
from .stream import fixtures
from .route_tags import enable
from saccade import model as M


def slice_alignment(a,t):
    if a is None:return None
    ix=a.time==t
    if not bool(ix.any()):return None
    groups,inverse=torch.unique(a.group[ix],sorted=True,return_inverse=True)
    lanes=torch.empty_like(a.g_time)
    for lane,lo,hi in a.bounds:lanes[lo:hi]=lane
    ids,counts=torch.unique_consecutive(lanes[groups],return_counts=True)
    high=counts.cumsum(0)
    b=M.Aligned(a.lane[ix],torch.zeros_like(a.time[ix]),a.dst[ix],a.src[ix],inverse,
                [(int(l),int(h-k),int(h)) for l,h,k in zip(ids,high,counts)],
                torch.zeros_like(groups),a.g_phase[groups])
    if hasattr(a,'source_tag'):b.source_tag=a.source_tag[groups]
    return b


@torch.no_grad()
def main(stable,fp32):
    torch.set_num_threads(2);torch.manual_seed(93245)
    _,model=load_world();mem=model.denoiser.place;device=torch.device('cuda')
    n=2;N=128;P=8
    pos,_=fixtures(mem,n,N,'ordinary');uid=torch.arange(1,n+1,device=device)[:,None]
    fix=torch.randint(1,8,(n,N,2),device=device)
    hidden=[torch.randn(n,N,M.NT,256,device=device,dtype=torch.bfloat16) for _ in range(4)]
    if fp32:hidden=[h.float() for h in hidden]
    if stable:enable(mem)
    install(mem);captured={}
    def chunked(h):
        st=mem.empty(n,P,device);full=[]
        for left in range(0,N,64):
            t=torch.arange(left-P,left+64,device=device);ok=(t>=0)[None].expand(n,-1);ids=t.clamp_min(0)
            route=mem.route
            def save(*args):
                supported,aligned=route(*args)
                for j in range(P,P+64):captured[left+j-P]=supported[:,j:j+1],slice_alignment(aligned,j)
                return supported,aligned
            with patch.object(mem,'route',save):
                run=mem.run(st,pos[:,ids],t[None].expand(n,-1),fix[:,ids],torch.where(ok,uid,-1),ok,P)
            with torch.autocast("cuda",torch.bfloat16,enabled=not fp32):
                full.append(torch.stack([mem.chunk(s,x[:,ids],run)[:,P:] for s,x in enumerate(h)]))
            st=run.next_state()
        return torch.cat(full,2)
    ref=chunked(hidden)
    different=[v.clone() for v in hidden]
    for v in different:v[:,75:]*=-2
    changed=chunked(different)
    assert torch.equal(ref[:,:,:80],changed[:,:,:80]) and not torch.equal(ref[:,:,80:],changed[:,:,80:])
    out={'future_causality_exact':True};collected={}
    for name,cls in [('packed',PackedStream),('direct',DirectStream)]:
        for matched in (False,True):
            st=cls(mem,n,device);rows=[]
            native=mem.route
            with torch.autocast("cuda",torch.bfloat16,enabled=not fp32):
                for t in range(N):
                    fn=(lambda *_:captured[t]) if matched else native
                    with patch.object(mem,'route',fn):
                        sl=slice(t,t+1);st.read(pos[:,sl],torch.full_like(uid,t),uid,fix[:,sl]);rows.append(torch.stack(st.values))
                    st.capture=[v[:,sl] for v in hidden];st.commit()
            data=torch.cat(rows,2);collected[name,matched]=data
            out[f'{name}_matched_{matched}']={'relative':float((data-ref).double().norm()/ref.double().norm()),'absolute_max':float((data-ref).abs().max())}
    out['direct_vs_packed_stream']=float((collected['direct',False]-collected['packed',False]).norm()/collected['packed',False].norm())
    (OUT/f'table_check_stable{int(stable)}_fp32{int(fp32)}.json').write_text(json.dumps(out,indent=2)+'\n')
    print(out)
    if stable and fp32:assert out['packed_matched_True']['relative']<.003 and out['direct_matched_True']['relative']<.003
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--stable',action='store_true');p.add_argument('--fp32',action='store_true');main(**vars(p.parse_args()))
