"""Frozen-world stream with bounded learned-address means and a ridge fallback on overflow."""
import torch
from torch.nn import functional as F
from saccade import model as M
from .stream import RankOneStream
from .route_tags import phase_tag


class PackedStream(M.PlaceStream):
    def __init__(self,mem,n,device,capacity=None):
        M.PlaceReads.__init__(self,mem,{})
        self.uid=torch.full((n,),-1,device=device,dtype=torch.long)
        self.seen=torch.empty((n,0,4),device=device,dtype=torch.long)
        self.pending=[]; self.capture=None;self.values=None
        self.banks=len(mem.stores); self.width=M.SLOTS*mem.c;d=mem.stores[0].W1.out_features
        ph=len(mem.location.W)
        self.budget=self.banks*(8*d*d+4*d*self.width)
        maximum=(self.budget-8)//(self.banks*(2*self.width+4)+4*ph)
        self.capacity=maximum if capacity is None else capacity
        if not 0<self.capacity<=maximum:raise ValueError("Capacity outside the native persistent bank budget")
        self.tags=torch.zeros((n,self.capacity,ph),device=device)
        self.count=torch.zeros(n,device=device,dtype=torch.long)
        self.means=torch.zeros((n,self.capacity,self.banks,self.width),device=device,dtype=torch.float16)
        self.mass=torch.zeros((n,self.capacity,self.banks),device=device)
        self.shared=False;self.dense=False

    def fork(self):
        z=super().fork()
        if not self.dense:self.shared=z.shared=True
        return z

    def own(self):
        if self.shared:
            self.tags=self.tags.clone();self.count=self.count.clone()
            self.means=self.means.clone();self.mass=self.mass.clone()
            self.shared=False

    def index(self,lanes,phase):
        valid=torch.arange(self.capacity,device=phase.device)[None]<self.count[lanes,None]
        eq=valid&(self.tags[lanes]==phase[:,None]).all(-1)
        return eq.int().argmax(-1),eq.any(-1)

    @torch.no_grad()
    def promote(self):
        """Reconstruct the ridge fit to all accumulated observations (subject to FP16 mean rounding)."""
        mem=self.mem;d=mem.stores[0].W1.out_features;dev=self.uid.device
        self.prior=torch.stack([st.W2_0 for st in mem.stores])
        self.eye=torch.eye(d,device=dev,dtype=torch.float64)/mem.lam
        Ps=[];Ws=[]
        with torch.autocast(dev.type,enabled=False):
            for lane,n in enumerate(self.count.tolist()):
                ps=[];ws=[]
                for s in range(self.banks):
                    k=mem.feature(s,self.tags[lane,:n]).double()
                    w=self.mass[lane,:n,s,None].double()
                    y=self.means[lane,:n,s].double()
                    W0=self.prior[s].double()
                    normal=torch.eye(d,device=dev,dtype=torch.float64)*mem.lam+k.T@(w*k)
                    chol=torch.linalg.cholesky(normal)
                    ps.append(torch.cholesky_inverse(chol))
                    ws.append((W0+torch.cholesky_solve(k.T@(w*(y-k@W0.T)),chol).T).float())
                Ps.append(torch.stack(ps));Ws.append(torch.stack(ws))
        self.P=torch.stack(Ps);self.W=torch.stack(Ws)
        self.pending=[(w,u) for w,u,_ in self.pending]
        self.dense=True
        del self.tags,self.means,self.mass,self.count

    @torch.no_grad()
    def read(self,pos,ts,uid,fix):
        if self.dense:return RankOneStream.read(self,pos,ts,uid,fix)
        mem=self.mem;dev=pos.device;self.frame=(pos,ts,uid);self.phase=mem.location.phase(pos)[:,0]
        self.tag=phase_tag(mem.location,pos)[:,0] if getattr(mem,"stable_source_tags",False) else self.phase
        lanes=torch.arange(len(pos),device=dev)
        reset=uid[:,0]!=self.uid
        if bool(reset.any()):
            self.own()
            self.count=torch.where(reset,0,self.count)
        self.uid=uid[:,0]
        if len(self.pending)>mem.window:
            writes,old_uid,phase=self.pending[0]
            valid=old_uid[:,0]==self.uid
            slot,known=self.index(lanes,phase)
            alloc=valid&~known
            if bool((alloc&(self.count==self.capacity)).any()):
                self.promote()
                return RankOneStream.read(self,pos,ts,uid,fix)
            self.own();self.pending.pop(0)
            slot=torch.where(alloc,self.count,slot)
            self.tags[lanes,slot]=torch.where(valid[:,None],phase,self.tags[lanes,slot])
            self.count+=alloc
            v=torch.stack([z[1][:,0] for z in writes],1)
            w=torch.stack([z[2][:,0] for z in writes],1)
            old=self.means[lanes,slot].float()
            sw=torch.where(alloc[:,None],0.,self.mass[lanes,slot])
            dw=w*valid[:,None];nw=sw+dw
            next_mean=torch.where(alloc[:,None,None],v,old+(dw/nw.clamp_min(1e-12))[:,:,None]*(v-old))
            self.means[lanes,slot]=next_mean.half();self.mass[lanes,slot]=nw
        supported,a=mem.route(self.seen,uid,ts,pos,torch.ones_like(ts,dtype=torch.bool))
        unsupported=(~supported)[...,None]&F.pad(mem.location.world,(0,1))
        idx,known=self.index(lanes,self.tag)
        if a is not None:
            donor_lanes=torch.empty_like(a.g_time)
            for l,lo,hi in a.bounds:donor_lanes[lo:hi]=l
            dj,dhit=self.index(donor_lanes,getattr(a,"source_tag",a.g_phase))
            unsupported[a.lane,a.time,a.dst]=False
        vals=[]
        for s,st in enumerate(mem.stores):
            with torch.autocast(dev.type,enabled=False):
                q=mem.feature(s,self.phase)
                base=q@st.W2_0.T
                mass=(q.square().sum(-1)*self.mass[lanes,idx,s]*known)[:,None]
                y=(mem.lam*base+mass*self.means[lanes,idx,s].float())/(mass+mem.lam)
                y=y.unflatten(-1,(M.SLOTS,mem.c))
                if a is not None:
                    qd=mem.feature(s,a.g_phase)
                    md=(qd.square().sum(-1)*self.mass[donor_lanes,dj,s]*dhit)[a.group,None]
                    base_d=(qd@st.W2_0.T).unflatten(-1,(M.SLOTS,mem.c))[a.group,a.src]
                    past=self.means.view(*self.means.shape[:-1],M.SLOTS,mem.c)[a.lane,dj[a.group],s,a.src].float()
                    y[a.lane,a.dst]=(mem.lam*base_d+md*past)/(md+mem.lam)
            empty=(q@st.W2_0.T).unflatten(-1,(M.SLOTS,mem.c))
            vals.append(torch.where(unsupported[:,0,:,None],empty,y).flatten(-2)[:,None])
        self.values=vals;self.look(fix)

    @torch.no_grad()
    def commit(self):
        super().commit()
        if not self.dense:
            writes,uid=self.pending.pop()
            self.pending.append((writes,uid,self.tag))

    def queue_tape(self,writes,uid):
        self.pending.append((writes,uid) if self.dense else (writes,uid,self.tag))
