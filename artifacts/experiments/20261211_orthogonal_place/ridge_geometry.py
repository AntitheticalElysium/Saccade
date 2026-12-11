"""Counterfactual ridge with an explicit storage-code geometry and the original learned per-pose prior."""
from types import MethodType
import torch
from saccade import model as M
from .bank import address_indices,codebook,tags


def install(mem,geometry,width=256):
    tags.enable(mem)
    if geometry!="learned":
        mem.register_buffer('binding_codes',codebook(geometry,width,mem.location.W.device),persistent=False)
    else: mem.register_buffer('binding_codes',None,persistent=False)
    def chunk(self,s,h,run):
        st=run.state;L=run.uid.shape[1];P=run.prefix;js=L-P
        def join(name,part):return torch.cat((st[name],part[:,P:]),1)
        wp=join('pend_pos',run.pos)[:,:L-1];eu=join('pend_uid',run.uid)[:,:L-1]
        if s==0:run.binding_ids=address_indices(self,run,wp,eu)
        wi,qi,di=run.binding_ids
        eh=torch.cat((st['pend_h'][:,s].to(h.dtype),h[:,P:]),1)[:,:L-1]
        vals=self.value(s,eh,join('pend_fix',run.fix)[:,:L-1])
        good=(join('pend_ok',run.valid)[:,:L-1]&run.valid[:,1:]&(eu==run.uid[:,1:]))
        pc,wd=st['P'][:,s],st['Wd'][:,s];old=st['uid'];W0=self.stores[s].W2_0
        with torch.autocast(h.device.type,enabled=False):
            native_keys=self.feature(s,self.location.phase(wp));query=self.feature(s,self.location.phase(run.pos))
            def bind(k,ids):
                return k if self.binding_codes is None else self.binding_codes[ids]*k.norm(dim=-1,keepdim=True)
            k=bind(native_keys,wi)*good[...,None]
            v=vals-native_keys@W0.T
            w=self.weight(s,vals)
            if run.scale is not None:w=w*join('pend_scale',run.scale)[:,:L-1]
            cw=eu==old[:,None];kf=k.double().transpose(1,2)
            ph=torch.where(cw[:,None,:],pc@kf,kf/self.lam)
            gram=(k.double()@ph)*(eu[:,:,None]==eu[:,None,:])
            system=.5*(gram+gram.transpose(1,2))+torch.diag_embed(torch.where(good,w.reciprocal(),1.).double())
            l=torch.linalg.cholesky(system)
            U=torch.linalg.solve_triangular(l,ph.transpose(1,2),upper=False).transpose(1,2)
            r=torch.linalg.solve_triangular(l,((v-(k@wd.transpose(1,2))*cw[...,None])*good[...,None]).double(),upper=False)
            clock=torch.arange(L-1,device=h.device);times=torch.arange(L,device=h.device)
            vis=(clock[None,None,:]+1<=times[None,:,None])&good[:,None,:]&(eu[:,None,:]==run.uid[:,:,None])
            q=bind(query,qi)
            y=query@W0.T+(q@wd.transpose(1,2))*(run.uid==old[:,None])[...,None]+((q@U.float())*vis)@r.float()
            y=y.unflatten(-1,(M.SLOTS,self.c))
            a=run.aligned
            if a is not None:
                learned=self.feature(s,a.g_phase);assigned=bind(learned,di)
                result=[]
                for lane,lo,hi in a.bounds:
                    t=a.g_time[lo:hi];z=assigned[lo:hi]
                    base=(z@wd[lane].T)*(run.uid[lane,t]==old[lane])[:,None]
                    result.append(learned[lo:hi]@W0.T+base+((z@U[lane].float())*vis[lane,t])@r[lane].float())
                y=y.clone()
                y[a.lane,a.time,a.dst]=torch.cat(result).unflatten(-1,(M.SLOTS,self.c))[a.group,a.src]
            with torch.no_grad():
                suid=torch.where(run.valid[:,js],run.uid[:,js],old)
                select=good&(clock[None,:]+1<=js)&(eu==suid[:,None]);u=U*select[:,None,:]
                po=torch.where((old==suid)[:,None,None],pc,torch.eye(k.shape[-1],dtype=pc.dtype,device=h.device)/self.lam)-u@u.transpose(1,2)
                new_w=wd*(old==suid)[:,None,None]+(r*select[...,None]).transpose(1,2).float()@U.transpose(1,2).float()
                run.snaps[s]=dict(P=.5*(po+po.transpose(1,2)),Wd=new_w,uid=suid)
                run.pend[s]=h[:,js-self.window:].detach().to(torch.bfloat16)
        prior=(query@W0.T).unflatten(-1,(M.SLOTS,self.c))
        return torch.where(run.unsupported[...,None],prior,y).flatten(-2)
    mem.chunk=MethodType(chunk,mem)
