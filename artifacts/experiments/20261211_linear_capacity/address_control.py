"""Capacity-control bank: equality kernel on the already learned pose phases, unlimited addresses."""
from types import MethodType
import torch
from saccade import model as M
from .route_tags import phase_tag


def install(mem):
    original=mem.chunk
    mem.address_history={}
    def chunk(self,s,h,run):
        # This evaluator processes four whole recorded episodes in time order.
        # Prefixes may repeat. Only score-window sightings create new writes.
        p=run.prefix; native_state=run.state
        val=self.value(s,h[:,p:],run.fix[:,p:])
        with torch.autocast(h.device.type,enabled=False):
            wt=self.weight(s,val)
            if run.scale is not None:wt=wt*run.scale[:,p:]
            phase=self.location.phase(run.pos)
            q=self.feature(s,phase); learned_prior=q@self.stores[s].W2_0.T
            if bool((run.ts[:,p]==0).all()):
                self.address_history[s]=None
            assert self.address_history.get(s) is not None or bool((run.ts[:,p]==0).all())
            tags=phase_tag(self.location,run.pos) if getattr(self,"stable_source_tags",False) else phase
            current=(tags[:,p:],run.ts[:,p:],run.uid[:,p:],val,wt)
            old=self.address_history.get(s)
            block=[torch.cat((a,b),1) for a,b in zip(old,current)] if old is not None else list(current)
            self.address_history[s]=[v.detach() for v in block]
            hist,clock,episode,values,weight=block
            def retrieve(lane,t,asked,k,prior):
                # union/factorisation of phases is only an equality test;
                # future values cannot be read due to the causal time mask.
                both=torch.cat((hist[lane],asked))
                _,ids=torch.unique(both,dim=0,return_inverse=True)
                n=hist.shape[1]
                matches=(ids[n:,None]==ids[None,:n])&(clock[lane,None,:]+self.window+1<=run.ts[lane,t,None])&(episode[lane,None,:]==run.uid[lane,t,None])
                weights=matches.float()*weight[lane]
                knorm=k.square().sum(-1,keepdim=True)
                mass=weights.sum(-1,keepdim=True)*knorm
                return (self.lam*prior+knorm*(weights@values[lane]))/(self.lam+mass)
            t=torch.arange(run.ts.shape[1],device=h.device)
            data=torch.stack([retrieve(i,t,tags[i],q[i],learned_prior[i]) for i in range(len(h))])
            data=data.unflatten(-1,(M.SLOTS,self.c));a=run.aligned
            if a is not None:
                key=self.feature(s,a.g_phase);base=key@self.stores[s].W2_0.T
                donor_tag=getattr(a,"source_tag",a.g_phase)
                donors=[retrieve(i,a.g_time[lo:hi],donor_tag[lo:hi],key[lo:hi],base[lo:hi]) for i,lo,hi in a.bounds]
                data[a.lane,a.time,a.dst]=torch.cat(donors).unflatten(-1,(M.SLOTS,self.c))[a.group,a.src]
        empty=(q@self.stores[s].W2_0.T).unflatten(-1,(M.SLOTS,self.c))
        result=torch.where(run.unsupported[...,None],empty,data)
        # The host evaluator still expects the native carrier schema for its
        # unchanged routing history. Do not interpret this diagnostic's speed.
        js=run.ts.shape[1]-p
        run.snaps[s]=dict(P=native_state["P"][:,s],Wd=native_state["Wd"][:,s],uid=run.uid[:,js])
        run.pend[s]=h[:,js-self.window:].detach().to(torch.bfloat16)
        return result.flatten(-2)
    mem.chunk=MethodType(chunk,mem)
