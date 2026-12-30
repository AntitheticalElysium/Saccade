"""One row per time. All readers get the same learned key and uncollapsed field types.

The only candidate sampling here is stratified by recording time / retinal cell.
There is no position lookup, visual matcher or access to a stored target.
"""
from dataclasses import dataclass, fields
from startup import AS, M, torch, nn, F, same, CAP, T, P, ids, batch_take, checkpoint
import relation17 as S


def cat(xs,axis=-1):
    return torch.cat(tuple(xs),axis)


def one(x,n):
    return (x[...,None]==ids(n,x)).float()


def make_fields(cfg,old):
    # 2 learned views per field. 4 sensory fields x 12 + 9 moment fields x 8 = 120.
    cfg=dict(cfg["memory"]["asking"],view_thing=6,view_moment=4,slots=9,late={})
    things=dict(look=16,sharp=64,ray=4,notes=64)
    moments=dict(**old.moments,where=8)
    f=AS.Fields(things,moments,cfg)
    assert f.T+f.M==120
    return f


def width(f):
    return sum(f.things.values())+sum(f.moments.values())


@dataclass
class Rows:
    # No simulator matrix, absolute point, uncorrupted motion or external position.
    word: torch.Tensor
    there: torch.Tensor
    look: torch.Tensor
    sharp: torch.Tensor
    fixation: torch.Tensor
    depth: torch.Tensor
    notes: torch.Tensor
    world: torch.Tensor

    def part(self,k):
        return Rows(*(getattr(self,a.name)[k] for a in fields(self)))

    def fork(self):
        return Rows(*(getattr(self,a.name).clone() for a in fields(self)))

    def moments(self,f):
        return dict(zip(f.moments,self.word.split(list(f.moments.values()),-1),strict=True))

    def belief(self,f):
        return self.moments(f)["belief"]


def blank(model,b,device):
    f=model.denoiser.place.fields
    def zeros(*size,dtype=torch.bfloat16 if device.type=="cuda" else torch.float32):
        return torch.zeros(b,CAP,*size,device=device,dtype=dtype)
    return Rows(zeros(sum(f.moments.values())),zeros(len(f.moments),dtype=torch.bool),
                zeros(81,16),zeros(9,64),zeros(9,dtype=torch.long),zeros(81,dtype=torch.float32),
                zeros(81,64),zeros(dtype=torch.long)-1)


def settle(book,f,t,surprise):
    # Consequences of a transition are attached only when observed.
    ts=t["ts"][:,P]
    j=(ts-1).clamp_min(0)
    b=ids(len(j),j)
    valid=(book.world[b,j]==t["world"][:,P]) & (ts>0)
    words=book.moments(f)
    vals=dict(came=torch.stack((M.SYMLOG(t["reward"][:,P]),t["terminated"][:,P].float()),-1),
              surprised=surprise,executed=one(t["prev_action"][:,P]+1,7))
    for k,v in vals.items():
        w=words[k]
        w[b,j]=torch.where(valid[:,None],v.to(w.dtype),w[b,j])
        book.there[b,j,list(f.moments).index(k)] |= valid


@torch.no_grad()
def capture(f,p,t,b,where,surprise):
    # A single row, filled by perception, belief, then the scored denoiser pass.
    ok=t["valid"][:,P:]
    nxt=F.pad(ok[:,1:]&~t["first"][:,P+1:],(0,1))
    after=lambda v:F.pad(v[:,1:],(0,0,0,1))
    vals=dict(light=p.v, moved=t["felt"][:,P:,:3],command=one(t["prev_action"][:,P:]+1,7),
              told=t["felt"][:,P:,3:],belief=b,
              came=after(torch.stack((M.SYMLOG(t["reward"][:,P:]),t["terminated"][:,P:].float()),-1)),
              surprised=after(surprise),executed=after(one(t["prev_action"][:,P:]+1,7)),where=where)
    assert list(vals)==list(f.moments)
    there=torch.stack([nxt if n in f.NEXT else ok for n in vals],-1)
    at=M.window(p.fix)
    d=t["range"][:,P:]
    if f.watching:
        for i,(n,x) in enumerate(vals.items()):
            f.observe(n,x.detach().float(),there[...,i])
        f.observe("look",p.p.detach().float())
        f.observe("sharp",p.g.detach().float())
        f.observe("ray",retina(d,ids(81,d)[None,None].expand_as(d)))
    return Rows(cat(z.float() for z in vals.values()),there,p.p.detach(),p.g.detach(),at,d,
                p.p.new_zeros(*p.p.shape[:-1],64),t["world"][:,P:])


@torch.no_grad()
def commit(book,chunk,ts,ok):
    b=ids(len(ts),ts)[:,None].expand_as(ts)
    i,k=b[ok],ts[ok]
    for a in fields(chunk):
        src,dst=getattr(chunk,a.name),getattr(book,a.name)
        dst[i,k]=src[ok].to(dst.dtype)


def retina(depth,cell):
    # A camera-local ray, not a world point.
    return cat((S.rays(depth.device)[cell],depth.float().clamp_min(.01).log()[...,None]))


def stratified(total,size,rng):
    # One uniform draw in each of equally sized bins. For total<=size take *all*.
    i=ids(size,total)[None]
    u=torch.rand((len(total),size),device=total.device,generator=rng)
    j=((i+u)*(total[:,None]/size)).long()
    return torch.where(total[:,None]<=size,i,j).minimum((total-1).clamp_min(0)[:,None]),i<total[:,None]


@dataclass
class Offers:
    key: torch.Tensor
    raw: torch.Tensor
    born: torch.Tensor

    def part(self,i):
        return Offers(self.key[i],self.raw[i],self.born[i])

    def to(self,*args):
        return Offers(*(x.to(*args) for x in (self.key,self.raw,self.born)))


def encode(f,book,j,cell,patch,visual=None,with_notes=True):
    """j = row for the moment fields. visual can differ only in the broken-binding test.
    A whole moment has no patch. Its 4 sensory fields are then absent, not black."""
    b=ids(len(j),j)[:,None]
    v=j if visual is None else visual
    loc=book.fixation[b,v]
    hit=loc==cell[...,None]
    glimpse=hit.any(-1)&patch
    field_at=hit.long().argmax(-1)
    depth=book.depth[b,v,cell]
    senses=dict(look=book.look[b,v,cell],sharp=book.sharp[b,v,field_at],
                ray=retina(depth,cell),notes=book.notes[b,v,cell])
    keep=dict(look=patch,sharp=glimpse,ray=patch,notes=patch&with_notes)
    times=book.word[b,j].split(list(f.moments.values()),-1)
    codes=dict(zip(f.moments,times,strict=True))
    observed=book.there[b,j].unbind(-1)
    on=dict(zip(f.moments,observed,strict=True))
    raw,keys=[],[]
    # Raw fields as well as a common learned search key. Private value maps are free to differ.
    with same(depth):
        for n,x in {**senses,**codes}.items():
            yes=keep[n] if n in keep else on[n]
            z=f.standard(n,x)*yes[...,None]
            raw.append(z)
            keys.append(f.seen(n,z,yes))
        return cat(keys),cat(raw)


def access(f,book,t,size,rng,test="normal",whole=True):
    """All old moments plus a random set of old individual sightings.
    The archive is renewed once per 64 live observations. A row at the last step
    of the previous block has no consequence available before the first look, so skip it."""
    start=t["ts"][:,P]
    n=(start-1).clamp_min(0)
    ix,ok=stratified(81*n,size,rng)
    j,cell=ix//81,ix%81
    visual=(j+n[:,None]//2)%n.clamp_min(1)[:,None] if test=="shuffle" else j
    if test=="moments":
        ok=ok&False
    if whole:
        at=ids(CAP,j)[None].expand(len(j),-1)
    else:
        at,_=stratified(n,size//4,rng)
    real=at<n[:,None]
    if not whole:
        real=real&(ids(at.shape[1],n)[None]<n[:,None])
    born=cat((at,j))
    visible=cat((at,visual))
    mask=cat((real,ok))&(book.world[ids(len(n),n)[:,None],born]==t["world"][:,P,None])
    patch=cat((torch.zeros_like(real),ok))
    key,raw=encode(f,book,born,cat((torch.zeros_like(at),cell)),patch,visible)
    return Offers(key,raw,born.masked_fill(~mask,-1))


def ask(q,x,there):
    y,count,recency,none=q(x,there)
    if q.one:
        y=y.unsqueeze(-2)
    return y*count[...,q.part],recency,none


def recall(q,x,there,key,value,born,now,gone,tally=None,simultaneous=False):
    # [B,L,W], [B,K,D], [B,K,V]. Empty competes with every real answer.
    data=x[:, :,None]
    y,rate,none=ask(q,data,there)
    age=(now[:,None,None]+(0 if simultaneous else ids(x.shape[1],x)[None,:,None])-born[:,None]).clamp_min(1).float().log()
    valid=(born>=0)[:,None]&~gone[...,None]
    nearest=age.masked_fill(~valid,100.).amin(-1,True)
    z=y.flatten(1,3).to(key.dtype)@key.transpose(1,2)
    z=z.view(len(x),x.shape[1],q.H,-1).float()-rate.squeeze(2)[...,None]*(age-nearest)[:,:,None]
    z=z.masked_fill(~valid[:,:,None],-torch.inf)
    w=cat((none.squeeze(2)[...,None],z)).softmax(-1)[...,1:]
    out=(w.flatten(1,2).to(value.dtype)@value).view(len(x),x.shape[1],q.H,-1)
    if tally is not None:
        tally(w.detach(),born,now)
    return cat((out.float(),w.sum(-1,True),(w*age[:,:,None]).sum(-1,True)/8)).flatten(-2)


class Inquiry(nn.Module):
    def __init__(self,cfg,f):
        super().__init__()
        a=cfg["memory"]["asking"]["mamba"]
        self.layers=tuple(a["layers"])
        self.width=a["values"]
        self.view=nn.Linear(width(f),len(self.layers)*self.width,bias=False)
        self.q=nn.ModuleList(AS.Question(256,f.sizes(),4,a,empty=False) for _ in self.layers)
        self.read=nn.ModuleList(nn.Sequential(nn.Linear(4*(self.width+2),128,bias=False),
                                            nn.SiLU(),nn.Linear(128,256,bias=False)) for _ in self.layers)
        for r in self.read:
            nn.init.zeros_(r[-1].weight)
        self.register_buffer("enabled",f.there(),persistent=False)
        self.denied=()
        self.trace=None
        self.source=None
        self.answers=None

    def past(self,offers,ts):
        val=self.view(offers.raw)
        return M.Past(offers.key.to(val.dtype),val,offers.born,ts)

    def nothing(self,n,device,rows=1):
        return M.Past(torch.zeros(n,1,120,device=device),torch.zeros(n,1,3*self.width,device=device),
                      torch.full((n,1),-1,device=device),torch.zeros(n,device=device,dtype=torch.long))

    def forward(self,x,past,fresh,k):
        if k in self.denied:
            return x
        p=x[:,::2]
        if self.source is not None:
            p=self.source[k]
        if self.answers is not None:
            self.answers.append(p.detach())
        gone=torch.zeros(p.shape[:2],device=p.device,dtype=torch.bool) if fresh is None else fresh.long().cumsum(1)>0
        value=past.what.unflatten(-1,(3,self.width))[:,:,k]
        def read(p,key,val):
            log=None if self.trace is None else lambda w,b,n:self.trace(k,w,b,n)
            return self.read[k](recall(self.q[k],p,self.enabled,key,val,past.born,past.now,gone,log))
        ans=checkpoint(read,p,past.key,value,use_reentrant=False) if torch.is_grad_enabled() else read(p,past.key,value)
        return torch.stack((x[:,::2]+ans.to(x.dtype),x[:,1::2]),2).flatten(1,2)



def complete(f,book,t,read,test="normal",limit=None):
    """Enumerate exactly. Temporal order [all unbound moments, then all 81 cells of each moment].
    Linear values separate into the moment and patch terms. Do not repeat a 256-channel
    belief 81 times and retain its full input to backpropagate through the projection.
    """
    start=t["ts"][:,P]
    n=(start-1).clamp_min(0)
    m=max(1,int(n.max())) if limit is None else limit
    b=ids(len(n),n)[:,None]
    j=ids(m,n)[None].expand(len(n),-1)
    v=(j+n[:,None]//2)%n.clamp_min(1)[:,None] if test=="shuffle" else j
    ok=(j<n[:,None])&(book.world[b,j]==t["world"][:,P,None])
    good=ok & (test!="moments")
    born=cat((j.masked_fill(~ok,-1),j[:,:,None].expand(-1,-1,81).masked_fill(~good[:,:,None],-1).flatten(1)))
    dtype=torch.bfloat16 if book.look.is_cuda else torch.float32
    with same(start):
        words=dict(zip(f.moments,book.word[b,j].split(list(f.moments.values()),-1),strict=True))
        present=dict(zip(f.moments,book.there[b,j].unbind(-1),strict=True))
        whole=f.whole(words,present)
        moment=f.moment(words,present,whole)
        depth=book.depth[b,v]
        cell=ids(81,n)[None,None].expand_as(depth)
        xy=retina(depth,cell)
        # Read sharp entries only where the fovea really did see them.
        sharp=book.sharp[b,v]
        z=f.standard("sharp",sharp)
        sharpkey=f.seen("sharp",z,torch.ones_like(sharp[...,0],dtype=torch.bool))
        where=book.fixation[b,v]
        def expand(a):
            return a.new_zeros(len(start),m,81,a.shape[-1]).scatter(2,where[...,None].expand_as(a),a)
        visual=dict(look=book.look[b,v],sharp=None,ray=xy,notes=book.notes[b,v])
        raw,keys=[],[]
        for name,data in visual.items():
            if name=="sharp":
                raw.append(expand(z).to(dtype))
                keys.append(expand(sharpkey).to(dtype))
            else:
                a=f.standard(name,data)
                raw.append(a.to(dtype))
                keys.append(f.seen(name,a,torch.ones_like(depth,dtype=torch.bool)).to(dtype))
        only=F.pad(moment.to(dtype),(f.T,0))
        both=cat((*keys,moment.to(dtype)[:,:,None].expand(-1,-1,81,-1)))
        key=cat((only,both.flatten(1,2)),1)
    how=read.view.weight
    split=sum(f.things.values())
    wm=F.linear(whole,how[:,split:])
    wi=F.linear(cat(raw),how[:,:split])
    val=cat((wm,(wi+wm[:,:,None]).flatten(1,2)),1)
    return M.Past(key,val,born,start)
