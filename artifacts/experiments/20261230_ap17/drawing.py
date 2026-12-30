"""The world may attend away from its spatial estimate. Geometry is one continuous cue.
The same stored evidence is searchable by every reader. No pose shortlist.
"""
import math
from startup import AS, M, torch, nn, F, same, CAP, T, P, ids, batch_take, checkpoint
from experience import cat,make_fields,width,encode,ask,stratified
import relation17 as S


class Picture(nn.Module):
    def __init__(self,cfg,old):
        super().__init__()
        self.fields=f=make_fields(cfg,old.fields)
        self.phi_v,self.gate,self.location,self.read_in=old.phi_v,old.gate,old.location,old.read_in
        self.share,self.c,self.H,self.context=2,16,4,old.context
        askset=cfg["memory"]["asking"]["world"]
        self.question=AS.Question(256,f.sizes(),4,askset,one=True,empty=False)
        self.content=nn.Linear(width(f),4*self.c,bias=False)
        self.result=nn.ModuleList(nn.Linear(4*(self.c+2),self.c,bias=False) for _ in range(4))
        # Signed and learned. Nothing makes a location mandatory for any of the four heads.
        self.direction=nn.Linear(256,4,bias=False)
        nn.init.zeros_(self.direction.weight)
        self.focus=nn.Parameter(torch.tensor([0.,4.,12.,32.]))
        self.register_buffer("enabled",f.there(),persistent=False)
        self.register_buffer("rays",F.normalize(S.rays("cpu"),dim=-1),persistent=False)
        self.setting=cfg["ap17"]
        self.deny=False
        self.trace=None

    inject=M.PlaceMemory.inject
    value=M.PlaceMemory.value

    def retrieve(self,s,x,key,val,meta):
        b,l=x.shape[:2]
        q,rate,none=ask(self.question,x,self.enabled)
        # 120 field coordinates, 4 for uncertain direction, age, eligibility, null, spare.
        g=(self.focus+8*self.direction(self.question.norm(x.float())).float()).clamp(-64,128)
        geo=F.pad(self.rays,(0,1),value=1.)[None,None,:,None]*g[...,None]
        query=cat((q,geo,rate[...,None],torch.ones_like(rate[...,None]),none[...,None],torch.zeros_like(none[...,None])))
        dt=val.dtype
        query=query.to(dt).view(b*l,1,-1,128)
        tags=meta.to(dt)
        body=key[:,None].expand(-1,l,-1,-1)
        keys=cat((body.to(dt),tags)).reshape(b*l,1,-1,128)
        # The last candidate is null. Real candidates bring their own age and mass.
        data=cat((val[:,None,:,:].expand(-1,l,-1,-1),1-tags[...,6:7],-tags[...,4:5]/8))
        data=F.pad(data,(0,128-data.shape[-1])).view(b*l,1,-1,128)
        y=F.scaled_dot_product_attention(query,keys,data,scale=1.)
        return self.result[s](y[...,:18].reshape(b,l,81,4*18))


def sample(f,rows,index,n,draws,gen,old):
    b,m=index.shape
    # One whole moment + n dates' cells sampled uniformly without replacement by strata.
    patch=torch.arange(n+1,device=index.device)>0
    p=patch.view(1,1,-1).expand(b,m,-1)
    cell=F.pad(((torch.rand((b,m,n),device=index.device,generator=gen)+ids(n,index))*81/n).long().clamp_max(80),(1,0))
    j=index[:,:,None].expand_as(cell).flatten(1)
    keys,raw=encode(f,rows,j,cell.flatten(1),p.flatten(1),with_notes=old)
    z=ids(b,index)[:,None]
    pt=rows.depth[z,j,cell.flatten(1)][...,None]*S.rays(index.device)[cell.flatten(1)]
    return keys,raw,pt.reshape(b,m,n+1,3),cell


class Draw(M.PlaceReads):
    """The denoiser writes notes once in its scored pass and retrieves on four pairs.
    The score difference due to location is finite, even if the place was misremembered."""
    def __init__(self,net,book,now,t,prior,rng,spatial="model",extra=None):
        super().__init__(net.denoiser.place,{})
        mem=self.mem
        self.fix=t["fixation"]
        self.now=now
        self.snapshot={}
        n=mem.setting["per_frame"]
        num=mem.setting["old_frames"]
        start=t["ts"][:,P]
        old,active=stratified((start-1).clamp_min(0),num,rng)
        fresh=ids(now.word.shape[1],start)[None].expand(len(start),-1)
        f=mem.fields
        with f.asked_by("drawing"):
            a,x,r0,self.oldcell=sample(f,book,old,n,active,rng,True)
            b,y,r1,self.cell=sample(f,now,fresh,n,None,rng,False)
        self.key=F.pad(cat((a,b),1),(0,0,0,1))
        self.contents=mem.content(cat((x,y),1)).unflatten(-1,(4,16))
        self.notes=book.notes[ids(len(old),old)[:,None,None],old[...,None],self.oldcell].flatten(1,2)
        born=cat((old,t["ts"][:,P:]))
        world=cat((batch_take(book.world,old).masked_fill(~active,-1),now.world))
        lag=t["ts"][...,None]-born[:,None]
        ok=(lag>=5)&(world[:,None]==t["world"][:,:,None])&(world[:,None]>=0)&t["valid"][:,:,None]
        if mem.deny:
            ok=ok&False
        ref=cat((batch_take(book.belief(f),old).float(),now.belief(f).float()),1)
        # [B,L,moments,8]. Never ask about t using t's own observation.
        def where(h):
            return net.space(h,ref[:,None],lag)
        if torch.is_grad_enabled():
            relations=checkpoint(where,prior,use_reentrant=False)
        else:
            relations=where(prior)
        if spatial=="none":
            confidence=0.
        else:
            confidence=1.
            if spatial=="instrument":    # judge intervention on the already fixed prior
                assert not torch.is_grad_enabled()
                relations=extra(born,t["ts"],relations)
        points=cat((r0,r1),1)
        self.snapshot.update(points=points,ref=ref,lag=lag,mask=ok)
        direction=S.directions(points[:,None],relations[:,:,:,None])*confidence
        direction=direction*(ids(n+1,start)>0)[None,None,None,:,None]
        age=lag.clamp_min(1).float().log()
        age=age-age.masked_fill(~ok,100.).amin(-1,True)
        age=age.masked_fill(~ok,0.)
        bias=torch.where(ok,0.,-1.e5)
        bits=torch.stack([-age,bias,torch.zeros_like(age),torch.zeros_like(age)],-1)
        meta=cat((direction,bits[:,:,:,None].expand(-1,-1,-1,n+1,-1))).flatten(2,3)
        self.meta=F.pad(meta,(0,0,0,1))
        self.meta[:,:,-1,6]=1.
        if mem.trace is not None:
            mem.trace(born,cat((self.oldcell,self.cell),1),world,ok)

    def write(self,s,x):
        # The notes of the current layer are usable within this block by later frames.
        # Later depths enter the common key only after the observation was completed.
        m=self.mem
        v=m.value(s,x[:,P:].detach(),self.fix[:,P:],ids(81,x))
        q=self.scale[:,P:] if self.scale is not None else v.new_full(v.shape[:2],math.exp(m.context))
        v=v*q[...,None,None]
        self.now.notes[...,s*16:s*16+16]=v.detach().to(self.now.notes.dtype)
        v=v.gather(2,self.cell[...,None].expand(-1,-1,-1,16)).flatten(1,2)
        v=cat((self.notes[...,s*16:s*16+16].to(v.dtype),v),1)
        patch=(ids(v.shape[1],x)%(self.cell.shape[-1])!=0)
        return F.pad(self.contents[:,:,s]+v.to(self.contents.dtype)*patch[None,:,None],(0,0,0,1))

    def __call__(self,i,x):
        s=i//2
        if s not in self.reads:
            with torch.autograd.graph.saved_tensors_hooks(torch.Tensor.detach,lambda z:z):
                vals=self.write(s,x)
                self.snapshot[s]=vals.detach()
                def read(z,key,v,info):
                    return self.mem.retrieve(s,z,key,v,info)
                args=x[:,:,:81],self.key,vals,self.meta
                r=checkpoint(read,*args,use_reentrant=False) if torch.is_grad_enabled() else read(*args)
                self.reads[s]=r
        return super().__call__(i,x)

