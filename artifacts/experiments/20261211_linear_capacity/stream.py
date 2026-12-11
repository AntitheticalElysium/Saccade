"""Exact full-width sequential ridge update at fixed slow weights. Isolated inference path."""
import argparse
import json
import time
import numpy as np
import torch
from torch.nn import functional as F
from .panel import OUT, load_world
from saccade import model as M


from .legacy_stream import LegacyStream


class RankOneStream(LegacyStream):
    """Carry the complete regression readout while the slow weights remain fixed."""
    def __init__(self,mem,n,device):
        super().__init__(mem,n,device)
        self.prior=torch.stack([st.W2_0.detach() for st in mem.stores])
        self.W=self.prior[None].expand(n,-1,-1,-1)
        del self.Wd
        self.eye=torch.eye(self.P.shape[-1],device=device,dtype=torch.float64)/mem.lam

    @torch.no_grad()
    def read(self,pos,ts,uid,fix):
        mem=self.mem
        self.frame=(pos,ts,uid)
        leaving=self.pending.pop(0) if len(self.pending)>mem.window else None
        supported,a=mem.route(self.seen,uid,ts,pos,torch.ones_like(ts,dtype=torch.bool))
        block=(~supported)[...,None]&F.pad(mem.location.world,(0,1))
        reset=self.uid!=uid[:,0]
        with torch.autocast(pos.device.type,enabled=False):
            if bool(reset.any()):
                self.P=torch.where(reset[:,None,None,None],self.eye,self.P)
                self.W=torch.where(reset[:,None,None,None],self.prior[None],self.W)
            if leaving is not None:
                key,val,wt=[torch.stack(col,1).squeeze(2) for col in zip(*leaving[0])]
                valid=(leaving[1]==uid)[:,0]
                # RLS gain uses the inverse covariance before this write. The
                # square-root form keeps the covariance subtraction symmetric.
                p=(self.P@key.double()[...,None]).squeeze(-1)
                inv=(1/wt.double()+(key.double()*p).sum(-1)).rsqrt()*valid[:,None]
                h=p*inv[...,None]
                e=(val-(self.W@key[...,None]).squeeze(-1))*inv.float()[...,None]
                self.W=torch.baddbmm(self.W.flatten(0,1),e.flatten(0,1)[:,:,None],
                                     h.float().flatten(0,1)[:,None,:]).reshape_as(self.W)
                self.P=torch.baddbmm(self.P.flatten(0,1),h.flatten(0,1)[:,:,None],
                                     h.flatten(0,1)[:,None,:],alpha=-1).reshape_as(self.P)
            self.uid=uid[:,0]
            phase=mem.location.phase(pos)[:,0]
            q=torch.stack([mem.feature(s,phase) for s in range(len(mem.stores))],1)
            now=(self.W@q[...,None]).squeeze(-1).transpose(0,1).unflatten(-1,(M.SLOTS,mem.c))
            if a is not None:
                key=torch.stack([mem.feature(s,a.g_phase) for s in range(len(mem.stores))])
                donors=[torch.bmm(key[:,lo:hi],self.W[lane].transpose(1,2)) for lane,lo,hi in a.bounds]
                aligned=torch.cat(donors,1).unflatten(-1,(M.SLOTS,mem.c))
                now[:,a.lane,a.dst]=aligned[:,a.group,a.src]
                block[a.lane,a.time,a.dst]=False
        # Match native autocast for the unsupported branch.
        empty=torch.bmm(q.transpose(0,1),self.prior.transpose(1,2)).unflatten(-1,(M.SLOTS,mem.c))
        values=torch.where(block[:,0][None,:,:,None],empty,now)
        self.values=[v.flatten(-2)[:,None] for v in values.unbind(0)]
        self.look(fix)


def fixtures(mem,n,length,panel):
    dev=mem.stores[0].W2_0.device
    def load(i,s):
        with np.load(OUT/"payload"/f"{panel}_{i}_{s}.npz") as z:return dict(z)
    parts=[[load(i,s) for s in range(4)] for i in range(n)]
    p=torch.as_tensor(np.stack([x[0]["pos"][:length] for x in parts]),device=dev)
    writes=[]
    for s in range(4):
        k=mem.feature(s,mem.location.phase(p))
        v=torch.as_tensor(np.stack([x[s]["value"][:length] for x in parts]),device=dev,dtype=torch.float32)
        w=torch.as_tensor(np.stack([x[s]["weight"][:length] for x in parts]),device=dev)
        writes.append((k,v,w))
    return p,writes


def replay(mem,n,length,panel,device,runs=3):
    pos,ws=fixtures(mem,n,length,panel)
    fix=torch.full((n,1,2),4,device=device,dtype=torch.long)
    timeline=torch.arange(length,device=device).expand(n,-1)
    uid=torch.arange(n,device=device)[:,None].expand(-1,length).clone()+1
    if n>1:uid[1,length//2:]+=n
    def inputs(stream,t,alternate=False):
        u=uid[:,t:t+1]+(1000 if alternate else 0)
        xy=pos[:,t:t+1]; tm=timeline[:,t:t+1]
        stream.read(xy,tm,u,fix)
        stream.pending.append(([(k[:,t:t+1],v[:,t:t+1],w[:,t:t+1]) for k,v,w in ws],u))
        stream.seen=torch.cat((stream.seen,torch.cat((u[...,None],tm[...,None],xy),-1)),1)
    def run(cls,collect):
        stream=cls(mem,n,device)
        if device.type=="cuda":torch.cuda.synchronize()
        t0=time.perf_counter();values=[]
        for t in range(length):
            inputs(stream,t)
            if collect and (t%7==0 or t==length-1):
                values.append(torch.stack(stream.values).float().cpu())
        if device.type=="cuda":torch.cuda.synchronize()
        sec=time.perf_counter()-t0
        return stream,sec,(torch.stack(values) if collect else None)
    s0,_,v0=run(LegacyStream,True);s1,_,v1=run(RankOneStream,True)
    def error(a,b):
        x=a.double();y=b.double()
        return dict(rel=float((x-y).norm()/x.norm().clamp_min(1e-12)),max=float((x-y).abs().max()))
    if device.type=="cuda": torch.cuda.synchronize()
    old=s1.W.clone();oldp=s1.P.clone(); seen=s1.seen.clone()
    fork=s1.fork();inputs(fork,length-1,True)
    assert torch.equal(s1.W,old) and torch.equal(s1.P,oldp) and torch.equal(s1.seen,seen)
    W=torch.stack([st.W2_0 for st in mem.stores])[None]@(s0.P*mem.lam).float()+s0.Wd
    checks=dict(read=error(v0,v1),P=error(s0.P,s1.P),W=error(W,s1.W))
    times={k:[] for k in ("native","rank_one")}
    del s0,s1,fork
    for i in range(runs):
        for cls,name in ((LegacyStream,"native"),(RankOneStream,"rank_one"))[::1 if i%2==0 else -1]:
            stream,dt,_=run(cls,False);times[name].append(1000*dt/length);del stream
    return dict(lanes=n,length=length,checks=checks,ms_batch=times,fork_isolated=True)


@torch.no_grad()
def main():
    parser=argparse.ArgumentParser();parser.add_argument("--cpu",action="store_true")
    a=parser.parse_args();torch.set_num_threads(2)
    if a.cpu:
        from .panel import CK
        from saccade import train as T
        m=M.M0(T.load_cfg());m.load_state_dict(torch.load(CK,mmap=True,map_location="cpu",weights_only=False)["model"])
        m.eval();dev=torch.device("cpu")
    else:
        _,m=load_world();dev=torch.device("cuda")
    out={}
    for panel,n,l in ([("ordinary",1,96)] if a.cpu else [("ordinary",1,128),("ordinary",8,192),("stress",1,1024)]):
        key=f"{panel}_{n}_{l}"
        out[key]=replay(m.denoiser.place,n,l,panel,dev,2 if l>500 else 3)
        print(key,out[key],flush=True)
        (OUT/f"stream_{dev.type}.json").write_text(json.dumps(out,indent=2)+"\n")
if __name__=="__main__":main()
