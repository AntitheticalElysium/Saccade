"""Differentiable bounded associative store. Slot geometry is downstream of the learned router."""
from importlib import import_module
from types import MethodType
import numpy as np
import torch
from saccade import model as M

tags=import_module("artifacts.experiments.20261211_linear_capacity.route_tags")
certificate=import_module("artifacts.experiments.20261211_linear_capacity.certificate")
CAPACITY=702


def codebook(mode,width,device,basis_seed=52801):
    if mode=="orthogonal":
        return None
    generator=np.random.default_rng(basis_seed)
    if mode in ("mub","flipped"):
        # Rotate the Appendix B bases into the first basis's coordinates.
        # Using all 16 x 16 Walsh coordinates gives the exact integer Gram / 16.
        q=int(np.sqrt(width))
        if q*q!=width:raise ValueError("The finite-field code requires a power of four")
        count=min(q*width,CAPACITY)
        book=certificate.vocab(q,count)[:,:width].astype(np.float32)/q
        # Small diagnostic widths can exhaust Appendix B's q complete bases.
        # Repeat a basis only beyond that stated range, and report that load.
        book=book[np.arange(CAPACITY)%count]
    elif mode in ("haar","balanced"):
        blocks=[np.eye(width)]
        while len(blocks)*width<CAPACITY:
            size=width-int(mode=="balanced")
            r,d=np.linalg.qr(generator.normal(size=(size,size)))
            block=r*np.sign(np.diag(d))
            if mode=="balanced":
                u=np.full(width,-1/np.sqrt(width));u[0]+=1
                house=np.eye(width)-2*np.outer(u,u)/(u@u)
                q=np.eye(width);q[1:,1:]=block
                block=house@q@house.T
            blocks.append(block)
        book=np.concatenate(blocks)[:CAPACITY].astype(np.float32)
    elif mode=="aliased":
        book=np.eye(width,dtype=np.float32)[np.arange(CAPACITY)%width]
    elif mode=="root":
        if width!=256: raise ValueError("The tested root construction has width 256")
        # R_3 in 128 orthogonal planes (Theorem 31). Spread allocations across
        # independent planes, then visit the remaining vertices of each hexagon.
        book=np.zeros((CAPACITY,width),np.float32)
        for i in range(CAPACITY):
            j=(2*(i%128));angle=np.pi*(i//128)/3
            book[i,j:j+2]=[np.cos(angle),np.sin(angle)]
    else:raise ValueError(mode)
    # The first width addresses get independent slots. Later bases keep their
    # own orthogonality; cross-basis angles are the controlled variable.
    perm=np.random.default_rng(90213)
    for start in range(width,CAPACITY,width) if mode!="root" else ():
        block=book[start:start+width];book[start:start+width]=block[perm.permutation(len(block))]
    if mode=="flipped":
        book[width:]*=np.random.default_rng(64519).choice([-1.,1.],size=(len(book)-width,1))
    return torch.as_tensor(book,device=device)


def address_indices(mem,run,write_pos,euid):
    """Recover episode-local first-observed IDs, including prefix and reset boundaries."""
    seen=run.seen
    phase=tags.phase_tag
    all_tags=phase(mem.location,seen[...,2:])
    write=phase(mem.location,write_pos);query=phase(mem.location,run.pos)
    a=run.aligned
    wd=torch.zeros(euid.shape,dtype=torch.long,device=euid.device)
    qd=torch.zeros_like(run.uid)
    donor=None if a is None else torch.empty_like(a.g_time)
    bounds={} if a is None else {b:(l,h) for b,l,h in a.bounds}
    for b in range(len(qd)):
        lo,hi=bounds.get(b,(0,0)); extra=[] if hi==lo else [a.source_tag[lo:hi]]
        v=torch.cat([all_tags[b],write[b],query[b],*extra]).cpu().numpy()
        ep=torch.cat([seen[b,:,0],euid[b],run.uid[b],*([] if not extra else [run.uid[b,a.g_time[lo:hi]]])]).cpu().numpy()
        ids=np.zeros(len(ep),dtype=np.int64);v=np.ascontiguousarray(v)
        # Distinct episode IDs and the stable phase are sufficient. Every query
        # and eligible write comes from the existing sightings tape.
        for uid in np.unique(ep):
            if uid<0:continue
            mask=ep==uid
            rows=v[mask].view(np.dtype((np.void,v.shape[1]*v.dtype.itemsize))).ravel()
            _,first,inv=np.unique(rows,return_index=True,return_inverse=True)
            lut=np.empty(len(first),np.int64);lut[np.argsort(first)]=np.arange(len(first))
            if len(first)>CAPACITY:raise OverflowError("Training chunk exceeded the tested episodic address budget")
            ids[mask]=lut[inv]
        ids=torch.as_tensor(ids[len(seen[b]):],device=euid.device)
        wd[b]=ids[:wd.shape[1]];qd[b]=ids[wd.shape[1]:wd.shape[1]+qd.shape[1]]
        if hi>lo:donor[lo:hi]=ids[-(hi-lo):]
    return wd,qd,donor


def install(mem,mode="orthogonal",width=256):
    if mode.endswith("_ridge"):
        from .ridge_geometry import install as install_ridge
        return install_ridge(mem,mode.removesuffix("_ridge"),width)
    tags.enable(mem)
    native_empty=mem.empty
    adaptive=mode.endswith(("_min","_task"))
    code=codebook(mode.removesuffix("_min").removesuffix("_task"),width,mem.location.W.device)
    dim=CAPACITY if code is None else width
    mem.register_buffer("address_codes",code,persistent=False)
    def empty(self,n,prefix,device):
        # The shared trainer retains its native pending observations and routing history.
        st=native_empty(n,prefix,device)
        st["P"]=torch.zeros(n,len(self.stores),CAPACITY,dtype=torch.float32,device=device)
        if adaptive:
            st["P"]=torch.stack((st["P"],torch.full_like(st["P"],-1)),2)
        st["Wd"]=torch.zeros(n,len(self.stores),dim,M.SLOTS*self.c,dtype=torch.float16,device=device)
        return st

    def chunk(self,s,h,run):
        code=self.address_codes
        st=run.state;L=run.uid.shape[1];P=run.prefix;js=L-P
        def join(name,part):return torch.cat((st[name],part[:,P:]),1)
        wp=join("pend_pos",run.pos);euid=join("pend_uid",run.uid)[:,:L-1]
        if s==0:
            run.storage_ids=address_indices(self,run,wp[:,:L-1],euid)
        wi,qi,di=run.storage_ids
        efix=join("pend_fix",run.fix)[:,:L-1]
        eh=torch.cat((st["pend_h"][:,s].to(h.dtype),h[:,P:]),1)[:,:L-1]
        val=self.value(s,eh,efix)
        clock=torch.arange(L-1,device=h.device);lanes=torch.arange(len(h),device=h.device)
        valid=run.valid[:,1:]&join("pend_ok",run.valid)[:,:L-1]&(euid==run.uid[:,1:])
        previous=st["Wd"][:,s];state_data=st["P"][:,s]
        mass0=state_data[:,0] if adaptive else state_data
        with torch.autocast(h.device.type,enabled=False):
            weights=self.weight(s,val)*valid
            if run.scale is not None:weights=weights*join("pend_scale",run.scale)[:,:L-1]
            if code is not None:
                if adaptive:
                    from .allocation import select
                    metric=None
                    if mode.endswith("_task"):
                        with torch.no_grad():
                            readout=torch.cat([self.read_in[layer].weight*self.gate[layer][:,None]
                                               for layer in range(s*self.share,(s+1)*self.share)])
                            metric=readout.T@readout
                    wid,qid,did,assigned=select(code,previous,mass0,state_data[:,1],st["uid"],wi,qi,di,euid,run.uid,weights,val,run.aligned,js,run.valid[:,js],metric)
                else:
                    wid,qid,did=wi,qi,di
                codes=code[wid];pair=(wi[:,:,None]==wi[:,None,:])&(euid[:,:,None]==euid[:,None,:])
                earlier=(clock[:,None]>=clock[None,:])
                cum=((pair&earlier)*weights[:,None,:]).sum(-1)
                old_mass=mass0.gather(1,wi)*(euid==st["uid"][:,None])
                gain=weights/(old_mass+cum).clamp_min(1e-12)
                base=(codes@previous.float())*(euid==st["uid"][:,None])[...,None]
                gram=codes@codes.transpose(1,2)
                lo=torch.tril(gram*(euid[:,:,None]==euid[:,None,:])*gain[...,None],diagonal=-1)
                delta=torch.linalg.solve_triangular(lo,(val-base)*gain[...,None],upper=False,unitriangular=True)

            def read(lane,times,ids,feature,assigned_ids=None):
                current=run.uid[lane,times];same=current==st["uid"][lane]
                visible=(clock[None,:]+1<=times[:,None])&(euid[lane,None,:]==current[:,None])
                selected=visible&(wi[lane,None,:]==ids[:,None])
                coeff=selected*weights[lane,None,:]
                c0=mass0[lane,ids]*same
                total=coeff.sum(-1)+c0
                norm=feature.square().sum(-1,keepdim=True);prior=feature@self.stores[s].W2_0.T
                if code is None:
                    weighted=coeff@val[lane]+c0[:,None]*previous[lane,ids].float()
                else:
                    z=code[assigned_ids]
                    mean=(z@previous[lane].float())*same[:,None]+((z@codes[lane].T)*visible)@delta[lane]
                    weighted=total[:,None]*mean
                return (self.lam*prior+norm*weighted)/(self.lam+norm*total[:,None])

            q=self.feature(s,self.location.phase(run.pos));times=torch.arange(L,device=h.device)
            full=torch.stack([read(l,times,qi[l],q[l],None if code is None else qid[l]) for l in range(len(h))]).unflatten(-1,(M.SLOTS,self.c))
            a=run.aligned
            if a is not None:
                k=self.feature(s,a.g_phase)
                aligned=torch.cat([read(l,a.g_time[lo:hi],di[lo:hi],k[lo:hi],None if code is None else did[lo:hi]) for l,lo,hi in a.bounds])
                full=full.clone()
                full[a.lane,a.time,a.dst]=aligned.unflatten(-1,(M.SLOTS,self.c))[a.group,a.src]
            with torch.no_grad():
                suid=torch.where(run.valid[:,js],run.uid[:,js],st["uid"])
                same=st["uid"]==suid;w=weights*((clock[None,:]+1<=js)&(euid==suid[:,None]))
                c0=mass0*same[:,None]
                new_mass=torch.scatter_add(c0,1,wi,w)
                if code is None:
                    update=val*w[...,None]
                    total=torch.scatter_add(previous.float()*c0[...,None],1,wi[...,None].expand_as(update),update)
                    result=(total/new_mass.clamp_min(1e-12)[...,None]).half()
                else:
                    d=delta*((clock[None,:]+1<=js)&(euid==suid[:,None]))[...,None]
                    result=(previous.float()*same[:,None,None]+codes.transpose(1,2)@d).half()
                if adaptive:new_mass=torch.stack((new_mass,assigned.float()),1)
                run.snaps[s]=dict(P=new_mass,Wd=result,uid=suid)
                run.pend[s]=h[:,js-self.window:].detach().to(torch.bfloat16)
        prior=(q@self.stores[s].W2_0.T).unflatten(-1,(M.SLOTS,self.c))
        return torch.where(run.unsupported[...,None],prior,full).flatten(-2)
    mem.empty=MethodType(empty,mem);mem.chunk=MethodType(chunk,mem)
    return mem
