"""Fixed-budget equality-kernel counterfactual, for frozen, episode-segmented chunk evaluation."""
from types import MethodType
import numpy as np
import torch
from saccade import model as M
from .route_tags import phase_tag


class Table:
    def __init__(self,mem,n,device):
        banks=len(mem.stores);kw=mem.stores[0].W1.out_features;ph=mem.location.W.shape[0]
        dv=M.SLOTS*mem.c
        self.budget=banks*(8*kw**2+4*kw*dv)
        self.capacity=(self.budget-8)//(banks*(dv*2+4)+ph*4)
        self.size=np.zeros(n,np.int64);self.tags=np.zeros((n,self.capacity,ph),np.float32)
        self.mean=torch.zeros((banks,n,self.capacity,dv),device=device,dtype=torch.float16)
        self.mass=torch.zeros((banks,n,self.capacity),device=device)
        self.allocated=(self.tags.nbytes+self.size.nbytes+self.mean.numel()*2+self.mass.numel()*4)//n
        assert self.allocated<=self.budget

    def codes(self,mem,run,write_phase):
        qp=phase_tag(mem.location,run.pos) if getattr(mem,"stable_source_tags",False) else mem.location.phase(run.pos)
        a=run.aligned
        donor=None if a is None else torch.empty(len(a.g_phase),device=qp.device,dtype=torch.long)
        wids=torch.empty(write_phase.shape[:2],device=qp.device,dtype=torch.long)
        qids=torch.empty(run.ts.shape,device=qp.device,dtype=torch.long)
        bounds={} if a is None else {b:(l,h) for b,l,h in a.bounds}
        for lane in range(len(qp)):
            w=write_phase[lane].detach().cpu().numpy()
            q=qp[lane].detach().cpu().numpy()
            l,h=bounds.get(lane,(0,0))
            parts=[w,q]
            if h>l:parts.append(getattr(a,"source_tag",a.g_phase)[l:h].detach().cpu().numpy())
            unique,inverse=np.unique(np.concatenate(parts),axis=0,return_inverse=True)
            unique[unique==0]=0.
            known={row.tobytes():i for i,row in enumerate(self.tags[lane,:self.size[lane]])}
            dest=[]
            for row in unique:
                key=row.tobytes()
                if key not in known:
                    slot=self.size[lane]
                    if slot==self.capacity:raise OverflowError("Learned address capacity exceeded")
                    known[key]=slot;self.tags[lane,slot]=row;self.size[lane]+=1
                dest.append(known[key])
            codes=torch.as_tensor(np.asarray(dest)[inverse],device=qp.device)
            wids[lane],qids[lane]=codes[:len(w)],codes[len(w):len(w)+len(q)]
            if h>l:donor[l:h]=codes[len(w)+len(q):]
        return wids,qids,donor


def install(mem):
    orig=mem.empty
    def empty(self,n,prefix,device):
        st=orig(n,prefix,device)
        self.packed=Table(self,n,device)
        for name in ("P","Wd"):
            st[name]=st[name].new_zeros((n,len(self.stores),1,1))
        return st

    def chunk(self,s,h,run):
        assert not torch.is_grad_enabled()
        st=run.state;prefix=run.prefix;L=run.uid.shape[1];js=L-prefix
        valid=run.valid
        assert bool(((run.uid==run.uid[:,[-1]])|~valid).all()),"Evaluator expects complete single-episode lanes"
        def cat(name,x):return torch.cat((st[name],x[:,prefix:]),1)
        phase=self.location.phase(run.pos)
        if s==0:
            wp=cat('pend_pos',run.pos)
            tags=phase_tag(self.location,wp) if getattr(self,"stable_source_tags",False) else self.location.phase(wp)
            run.exact_ids=self.packed.codes(self,run,tags)
        wids,qids,dids=run.exact_ids
        efix=cat("pend_fix",run.fix); eh=torch.cat((st["pend_h"][:,s].to(h.dtype),h[:,prefix:]),1)
        val=self.value(s,eh,efix)
        with torch.autocast(h.device.type,enabled=False):
            weights=self.weight(s,val)
            assert run.scale is None
            idx=torch.arange(L-1,device=h.device)
            good=cat("pend_ok",valid)[:,:L-1]&valid[:,1:]&(cat("pend_uid",run.uid)[:,:L-1]==run.uid[:,1:])
            base_mean=self.packed.mean[s];base_mass=self.packed.mass[s]
            avg=base_mean.clone();mass=base_mass.clone()
            lanes=torch.arange(len(h),device=h.device);after=[];scale=[]
            for j in range(L-1):
                slots=wids[:,j]; old=avg[lanes,slots].float(); sw=mass[lanes,slots]
                dw=torch.where(good[:,j],weights[:,j],0.)
                nw=sw+dw
                updated=(old+(dw/nw.clamp_min(1.e-12))[:,None]*(val[:,j]-old)).half()
                avg[lanes,slots]=updated;mass[lanes,slots]=nw
                after.append(updated);scale.append(nw)
                if j+1==js:carry=avg.clone(),mass.clone()
            history=torch.stack(after,1);total=torch.stack(scale,1)
            def read(lane,t,id_,feature):
                eligible=(id_[:,None]==wids[lane,:L-1])&good[lane]&(idx[None,:]+1<=t[:,None])
                latest=torch.where(eligible,idx,-1).amax(1)
                v=torch.where((latest>=0)[:,None],history[lane,latest.clamp_min(0)],base_mean[lane,id_]).float()
                w=torch.where(latest>=0,total[lane,latest.clamp_min(0)],base_mass[lane,id_])[:,None]
                m=w*feature.square().sum(-1,keepdim=True)
                return (self.lam*(feature@self.stores[s].W2_0.T)+m*v)/(self.lam+m)
            q=self.feature(s,phase);t=torch.arange(L,device=h.device)
            data=torch.stack([read(l,t,qids[l],q[l]) for l in range(len(h))]).unflatten(-1,(M.SLOTS,self.c))
            a=run.aligned
            if a is not None:
                qd=self.feature(s,a.g_phase)
                aligned=torch.cat([read(l,a.g_time[lo:hi],dids[lo:hi],qd[lo:hi]) for l,lo,hi in a.bounds]).unflatten(-1,(M.SLOTS,self.c))
                data[a.lane,a.time,a.dst]=aligned[a.group,a.src]
            base_mean.copy_(carry[0]);base_mass.copy_(carry[1])
        prior=(q@self.stores[s].W2_0.T).unflatten(-1,(M.SLOTS,self.c))
        run.snaps[s]=dict(P=st["P"][:,s],Wd=st["Wd"][:,s],uid=run.uid[:,js])
        run.pend[s]=h[:,js-self.window:].detach().to(torch.bfloat16)
        return torch.where(run.unsupported[...,None],prior,data).flatten(-2)
    mem.empty=MethodType(empty,mem);mem.chunk=MethodType(chunk,mem)
