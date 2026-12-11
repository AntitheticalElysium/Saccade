"""Combine route queries and exploit the analytic structure of the MUB writer."""
import torch
from torch.nn import functional as F
from saccade import model as M
from .live import CodedStream
from .bank import tags
from .structured import device_factors,energy


class FastCodedStream(CodedStream):
    def __init__(self,mem,n,device):
        super().__init__(mem,n,device)
        self.factors=device_factors(device)
        self.prior=torch.stack([s.W2_0.T for s in mem.stores])

    def _candidate_energy(self,matrix,values,start,stop):
        return energy(matrix,values.contiguous(),self.factors[start//256-1])[:,:stop-start].contiguous()

    @torch.no_grad()
    def read(self,pos,ts,uid,fix):
        self.frame=pos,ts,uid
        self.tag=tags.phase_tag(self.mem.location,pos)[:,0]
        phase=self.mem.location.phase(pos)[:,0]
        device=pos.device
        lane=torch.arange(len(pos),device=device)
        reset=self.uid!=uid[:,0]
        if reset.any():
            self.own()
            self.count[reset]=0
            self.assigned[reset]=-1
            self.mass[reset]=0
            self.coefficients[reset]=0
        self.uid=uid[:,0]
        supported,a=self.mem.route(self.seen,uid,ts,pos,torch.ones_like(ts,dtype=torch.bool))
        unsupported=(~supported)[...,None]&F.pad(self.mem.location.world,(0,1))
        n=len(pos);all_lanes=lane;phase_tag=self.tag
        if a is not None:
            bounds=torch.empty_like(a.g_time)
            for l,lo,hi in a.bounds:bounds[lo:hi]=l
            all_lanes=torch.cat([lane,bounds])
            phase_tag=torch.cat([phase_tag,a.source_tag])
            phase=torch.cat([phase,a.g_phase])
        with torch.autocast(device.type,enabled=False):
            if len(self.pending)>self.mem.window:self._write(*self.pending.pop(0))
            slot,hit=self.index(all_lanes,phase_tag)
            banks=torch.arange(self.banks,device=device)[None,:]
            key=torch.stack([self.mem.feature(s,phase) for s in range(self.banks)])
            base=torch.bmm(key,self.prior)
            mass=self.mass[all_lanes,:,slot].T*key.square().sum(-1)*hit
            ids=self.assigned[all_lanes,:,slot].long().clamp_min_(0)
            mean=self.coefficients[all_lanes[:,None],banks,ids.clamp_max(self.directions-1)].float()
            dense=(ids>=self.directions).any(1)
            for l in all_lanes[dense].unique().tolist():
                pick=dense&(all_lanes==l)
                mean[pick]=torch.bmm(self.book[ids[pick]].transpose(0,1),self.coefficients[l].float()).transpose(0,1)
            mixed=((self.mem.lam*base+mass[:,:,None]*mean.transpose(0,1))/(self.mem.lam+mass[:,:,None])).unflatten(-1,(M.SLOTS,self.mem.c))
            current=mixed[:,:n].clone()
            if a is not None:
                current[:,a.lane,a.dst]=mixed[:,n+a.group,a.src]
                unsupported[a.lane,a.time,a.dst]=False
        prior=torch.bmm(key[:,:n],self.prior).unflatten(-1,(M.SLOTS,self.mem.c))
        result=torch.where(unsupported[:,0][None,:,:,None],prior,current)
        self.values=[v.flatten(-2)[:,None] for v in result.unbind(0)]
        self.look(fix)
