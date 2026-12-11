"""Fold the diagonal-kernel ridge prior into each occupied address as one pseudocount."""
import torch
from saccade import model as M
from .packed_stream import PackedStream
from .stream import RankOneStream
from .route_tags import phase_tag


class DirectStream(PackedStream):
    @torch.no_grad()
    def promote(self):
        # Convert posterior means/counts to data-only means/counts for the
        # inherited general-ridge migration. The packed conversion adds one FP16
        # rounding at overflow; it never silently evicts an address.
        self.own()
        with torch.autocast(self.uid.device.type,enabled=False):
            for lane,n in enumerate(self.count.tolist()):
                for s,st in enumerate(self.mem.stores):
                    k=self.mem.feature(s,self.tags[lane,:n])
                    alpha=self.mem.lam/k.square().sum(-1).clamp_min(1e-30)
                    total=self.mass[lane,:n,s]
                    sw=(total-alpha).clamp_min(0)
                    posterior=self.means[lane,:n,s].float()
                    mean=(total[:,None]*posterior-alpha[:,None]*(k@st.W2_0.T))/sw.clamp_min(1e-12)[:,None]
                    self.means[lane,:n,s]=mean.half();self.mass[lane,:n,s]=sw
        super().promote()

    @torch.no_grad()
    def read(self,pos,ts,uid,fix):
        if self.dense:return RankOneStream.read(self,pos,ts,uid,fix)
        mem=self.mem;dev=pos.device;self.frame=pos,ts,uid;self.phase=mem.location.phase(pos)[:,0]
        self.tag=phase_tag(mem.location,pos)[:,0] if getattr(mem,"stable_source_tags",False) else self.phase
        lanes=torch.arange(len(pos),device=dev)
        reset=self.uid!=uid[:,0]
        if bool(reset.any()):
            self.own();self.count=torch.where(reset,0,self.count)
        self.uid=uid[:,0]
        if len(self.pending)>mem.window:
            writes,old_uid,old_phase=self.pending[0]
            valid=old_uid[:,0]==self.uid
            slot,known=self.index(lanes,old_phase);alloc=valid&~known
            if bool((alloc&(self.count==self.capacity)).any()):
                self.promote()
                return RankOneStream.read(self,pos,ts,uid,fix)
            self.own();self.pending.pop(0)
            slot=torch.where(alloc,self.count,slot)
            old=self.means[lanes,slot].float(); sw=self.mass[lanes,slot]
            with torch.autocast(dev.type,enabled=False):
                if bool(alloc.any()):
                    keys=[parts[0][alloc,0] for parts in writes]
                    old[alloc]=torch.stack([k@st.W2_0.T for k,st in zip(keys,mem.stores)],1)
                    sw[alloc]=torch.stack([mem.lam/k.square().sum(-1).clamp_min(1e-30) for k in keys],1)
                    self.tags[lanes[alloc],slot[alloc]]=old_phase[alloc]
                    self.count+=alloc
                v=torch.stack([z[1][:,0] for z in writes],1)
                dw=torch.stack([z[2][:,0] for z in writes],1)*valid[:,None];nw=sw+dw
                self.means[lanes,slot]=(old+(dw/nw.clamp_min(1e-12))[:,:,None]*(v-old)).half()
                self.mass[lanes,slot]=nw
        supported,a=mem.route(self.seen,uid,ts,pos,torch.ones_like(ts,dtype=torch.bool))
        idx,found=self.index(lanes,self.tag)
        values=self.means[lanes,idx].float().reshape(len(pos),self.banks,M.SLOTS,mem.c)
        missing=~(found&supported[:,0])
        if bool(missing.any()):
            # All cells at a new pose start with the learned prior. Routed cells
            # will be replaced by the old donor below.
            p=self.phase[missing]
            with torch.autocast(dev.type,enabled=False):
                keys=[mem.feature(s,p) for s in range(self.banks)]
                prior=torch.stack([k@st.W2_0.T for k,st in zip(keys,mem.stores)],1).unflatten(-1,(M.SLOTS,mem.c))
            values[missing]=prior
        if a is not None:
            lane=torch.empty_like(a.g_time)
            for l,lo,hi in a.bounds:lane[lo:hi]=l
            slot,ok=self.index(lane,getattr(a,"source_tag",a.g_phase))
            grid=self.means.view(len(pos),self.capacity,self.banks,M.SLOTS,mem.c)
            donors=grid[a.lane,slot[a.group],:,a.src,:].float()
            if not bool(ok.all()):
                with torch.autocast(dev.type,enabled=False):
                    p=a.g_phase
                    prior=torch.stack([mem.feature(s,p)@st.W2_0.T for s,st in enumerate(mem.stores)],1).unflatten(-1,(M.SLOTS,mem.c))
                donors=torch.where(ok[a.group,None,None],donors,prior[a.group,:,a.src,:])
            values[a.lane,:,a.dst,:]=donors
        self.values=[v.flatten(-2)[:,None] for v in values.unbind(1)];self.look(fix)
