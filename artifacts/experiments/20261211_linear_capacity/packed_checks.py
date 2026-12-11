"""Check the bounded streaming prototype, capacity transition, and copy-on-write."""
import json
import time
import numpy as np
import torch
from .panel import OUT,load_world
from .stream import RankOneStream,fixtures
from .packed_stream import PackedStream
from .direct import DirectStream

def feed(st,p,w,t,uid,fix):
    timer=torch.full_like(uid,t);pos=p[:,t:t+1]
    st.read(pos,timer,uid,fix)
    part=[(k[:,t:t+1],v[:,t:t+1],mass[:,t:t+1]) for k,v,mass in w]
    if isinstance(st,PackedStream):st.queue_tape(part,uid)
    else:st.pending.append((part,uid))
    st.seen=torch.cat((st.seen,torch.cat((uid[...,None],timer[...,None],pos),-1)),1)

@torch.no_grad()
def main(direct=False,stable=False):
    torch.set_num_threads(2);_,model=load_world();mem=model.denoiser.place;dev=torch.device('cuda')
    table=DirectStream if direct else PackedStream
    native_route=mem.route
    if stable:
        from .route_tags import enable
        enable(mem)
    tagged_route=mem.route
    out={}
    for n,length,panel in [(1,192,'ordinary'),(8,192,'ordinary'),(1,1024,'stress')]:
        p,w=fixtures(mem,n,length,panel);uid=torch.arange(n,device=dev)[:,None]+1
        fix=torch.full((n,1,2),4,device=dev,dtype=torch.long)
        times={'packed':[],'ridge':[]}
        for rep in range(3):
            for name,cls in list((('packed',table),('ridge',RankOneStream)))[::1 if rep%2==0 else -1]:
                mem.route=tagged_route if name=='packed' else native_route
                mem.stable_source_tags=stable and name=='packed'
                bank=cls(mem,n,dev)
                torch.cuda.synchronize();start=time.perf_counter()
                for t in range(length):feed(bank,p,w,t,uid+(10*(torch.arange(n,device=dev)[:,None]==1) if t>=length//2 else 0),fix)
                torch.cuda.synchronize();times[name].append(1000*(time.perf_counter()-start)/length)
                if name=='packed':
                    assert not bank.dense and torch.isfinite(bank.means).all()
                    old=bank.means.clone();counts=bank.count.clone(); fork=bank.fork()
                    feed(fork,p,w,0,uid+1000,fix)
                    assert torch.equal(bank.means,old) and torch.equal(bank.count,counts)
                    counts=counts.tolist()
        out[f'{panel}_{n}_{length}']=dict(ms_batch=times,fork_isolated=True)
    p,w=fixtures(mem,1,256,'stress');u=torch.ones((1,1),device=dev,dtype=torch.long);f=u[:, :, None].expand(-1,-1,2)*4
    bank=table(mem,1,dev,capacity=8);ref=RankOneStream(mem,1,dev)
    mem.route=tagged_route;mem.stable_source_tags=stable
    first=None;diff=[];vals=[]
    for t in range(256):
        for b in (bank,ref):feed(b,p,w,t,u,f)
        if bank.dense:
            if first is None:first=t
            a=torch.stack(ref.values);b=torch.stack(bank.values)
            diff.append(float((a-b).square().sum()));vals.append(float(a.square().sum()))
    assert first is not None
    out['overflow']=dict(capacity=8,first_dense=first,frames_compared=len(vals),rel_read=float(np.sqrt(sum(diff)/sum(vals))),
                         rel_P=float((bank.P-ref.P).norm()/ref.P.norm()),rel_W=float((bank.W-ref.W).norm()/ref.W.norm()))
    assert out['overflow']['rel_read']<.005
    name=('stable-' if stable else '')+('direct_stream.json' if direct else 'packed_stream.json')
    (OUT/name).write_text(json.dumps(out,indent=2)+'\n')
    print(out)
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--direct',action='store_true');p.add_argument('--stable',action='store_true');main(**vars(p.parse_args()))
