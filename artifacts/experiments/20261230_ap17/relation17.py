"""A queryable spatial readout. No state here. No image matching, odometric path or reference pose input."""
import math
from startup import torch, nn, F, M, P, CAP, ids, batch_take, same, SP


def relative(y,old):
    """Training/judge only. Express y relative to old, in old's local axes."""
    u,v=(y[...,:2]-old[...,:2]).unbind(-1)
    a=old[...,2]
    return torch.stack((u*a.cos()+v*a.sin(),v*a.cos()-u*a.sin(),y[...,2]-a),-1)


def mean(pred):
    return torch.stack((pred[...,0],pred[...,1],torch.atan2(pred[...,3],pred[...,2])),-1)


def pack(z):
    """Estimated displacement, unit heading, two log scales, correlation, log(1+kappa)."""
    with same(z):
        z=z.float()
        natural=z[...,2:4]*(1+z[...,2:4].square().sum(-1,True)).sqrt()
        mag=natural.norm(dim=-1,keepdim=True)
        direction=natural/mag.clamp_min(1e-5)
        return torch.cat((z[...,:2],direction,3.7*torch.tanh(z[...,4:6]/3.7)-.5,
                          .95*z[...,6:7].tanh(),mag.clamp_max(2000.).log1p()),-1)


def nll(x,y,parts=False):
    """Bivariate Student t, df=5, and von Mises. Use actual log densities, with the constants."""
    a=(y[...,:2]-x[...,:2])*(-x[...,4:6]).exp()
    u,v=a.unbind(-1)
    rho=x[...,6]
    det=1-rho.square()
    q=u.square()+(v-rho*u).square()/det
    pos=(math.log(2*math.pi)+x[...,4:6].sum(-1)+.5*det.log()+3.5*torch.log1p(q/5.))
    k=x[...,7].expm1()
    dot=x[...,2]*y[...,2].cos()+x[...,3]*y[...,2].sin()
    angle=math.log(2*math.pi)+torch.special.i0e(k).log()+k*(1-dot)
    if parts:
        return pos,angle,q
    return (pos+angle)/3.


class Spatial(nn.Module):
    """One readout for both beliefs. Each reference is an immutable percept-state code.
    The relative age is available as a date, in exactly the way it is in retrieval."""
    def __init__(self,w=256,h=256):
        super().__init__()
        self.norm=nn.RMSNorm(w,eps=1e-5)
        self.now=nn.Linear(w,h*2)
        self.old=nn.Linear(w,h*2,bias=False)
        self.age=nn.Linear(1,h*2,bias=False)
        self.out=nn.Sequential(nn.Linear(h,h),nn.SiLU(),nn.Linear(h,7))
        with torch.no_grad():
            # Begin facing the original direction with a broad distribution.
            self.out[-1].bias.zero_()
            self.out[-1].bias[2]=.7
            self.out[-1].bias[4:6]=.6

    def forward(self,b,r,lag):
        # b[..., W] r[..., K, W] or broadcast [B,1,K,W] and lag[...,K].
        now=self.now(self.norm(b)).unsqueeze(-2)
        then=self.old(self.norm(r.detach()))
        a,g=(now+then+self.age((lag.float().clamp_min(1).log()/4.)[...,None])).chunk(2,-1)
        return pack(self.out(F.silu(a)*g))


def indices(ts,age):
    """References into [older slots, new block]. ts [B,L] includes P prefix frames.
    Prefix belongs to old slots. Ages are nonnegative within each episode."""
    ix=ids(ts.shape[1],ts)[None,:,None]-P-age
    return torch.where(ix>=0,CAP+ix,(ts[...,None]-age).clamp_min(0))


def samples(ts,n,rng):
    """Always start, then 1, 2, 4, ... at fixed ages, plus log and linear random ages.
    No preference by evidence, movement, layout or task."""
    z=ts[...,None].clamp(min=1)
    draw=torch.rand((*ts.shape,n-6),generator=rng,device=ts.device)
    a,b=draw.chunk(2,-1)
    return torch.cat([z,z.minimum(ts.new_tensor([1,2,4,8,16])),
                      1+(a*z).long(),((z.float()+1).log()*b).exp().long().clamp_min(1).minimum(z)],-1)


def teach(net,state,prior,t,truth,refdata,pasttruth,n,rng):
    # truth and pasttruth are independent from refdata. Nothing returned here supplies a model input.
    lag=samples(t["ts"],n,rng)
    j=indices(t["ts"],lag)[:,P:]
    ref=batch_take(refdata,j)
    target=relative(truth[:,P:,None],batch_take(torch.cat((pasttruth,truth[:,P:]),1),j))
    ok=(t["valid"][:,P:] & ~t["first"][:,P:]).float()
    losses=[]
    for b in (prior[:,P:],state):
        out=net.space(b,ref,lag[:,P:])
        losses.append((nll(out,target).mean(-1)*ok).sum()/ok.sum().clamp_min(1))
    return losses


def start(net,state,t,refdata):
    """The estimated address filed with the moment. First observation defines the local chart."""
    lag=t["ts"][...,None]
    idx=indices(t["ts"],lag)[:,P:]
    out=net.space(state,batch_take(refdata,idx),lag[:,P:]).squeeze(-2)
    return torch.where(t["first"][:,P:,None],out.new_tensor([0,0,1,0,-5,-5,0,7]),out)


# Calibrated RGB-D camera. Body axes: forward, left, up. No global coordinate in these functions.
FOCAL=32/math.tan(math.radians(40))
C,S=math.cos(math.atan(.1)),math.sin(math.atan(.1))


def rays(device):
    pix=(torch.arange(9,device=device)*7+3.5-32)/FOCAL
    v,u=torch.meshgrid(pix,pix,indexing="ij")
    return torch.stack([C-S*v,-u,-S-C*v],-1).reshape(81,3)


def body(x,r):
    """An old local 3D return as seen by the inferred camera. Called only by the image predictor or judge."""
    f,l,h=x.float().unbind(-1)
    f,l=f-r[...,0],l-r[...,1]
    return torch.stack((r[...,2]*f+r[...,3]*l,r[...,2]*l-r[...,3]*f,h.expand_as(f)),-1)


def screen(x):
    f,l,h=x.unbind(-1)
    d=(C*f-S*h).clamp_min(.05)
    return (32-FOCAL*torch.stack([l,S*f+C*h],-1)/d[...,None])/7


def camera(t,relations):
    """Local points are filed only as keys for *later* queries. Each rotation of a past token uses
    only the action-state prediction, never the current observation. Position carries no world matrix."""
    depth=t["range"].float()
    points=torch.cat([depth[...,None]*rays(depth.device),depth[...,None]],-1)
    return torch.cat((points.new_zeros(*depth.shape[:2],12),points.flatten(-2),
                       relations.flatten(-2),t["felt"][...,:3]),-1)


def nearby(net,prior,t,refdata):
    z=t["ts"]
    lag=ids(4,z).flip(0)+1
    lag=lag.expand(*z.shape,4)
    idx=indices(z,lag)
    # No reference outside this life. Such positions are masked by the denoiser as well.
    ref=batch_take(refdata,idx)
    ref=ref.masked_fill((z[...,None]<lag)[...,None],0.)
    return net.space(prior,ref,lag).detach()


def past_angles(self,t,pos,at,lags):
    """AP1.6 temporal view rotation, now based on the prior distribution. As in AP1.6 the
    fast kernel does not differentiate through angle metadata. World retrieval does train the head."""
    if not lags.numel():
        return at.new_empty(*at.shape[:-1],self.blocks[0].attn.hd//2)
    with same(pos):
        rel=pos[...,336:-3].unflatten(-1,(4,8))[...,-len(lags):,:]
        xyz=body(at[...,:3],rel[...,None,:])
        uv=screen(xyz).clamp(-M.GRID,2*M.GRID)*at[...,3:]
        return self._rotary(t.expand(pos.shape[:2])[...,None]-lags,uv)


def directions(x,r):
    """Soft directional evidence for the denoiser. Unit ray with confidence, no visibility or
    eligibility decision. This computation is never an input to the belief or to its memory search."""
    v=body(x,r)
    length=v.norm(dim=-1).clamp_min(.1)
    spread=(2*r[...,4:6]).exp().sum(-1)/length.square()
    angular=(1.+spread+2*(-r[...,7]).exp()).rsqrt()
    # Blur the preference when predicted error exceeds a retinal cell.
    confidence=(1.+12*spread+20*(-r[...,7]).exp()).rsqrt()
    return torch.cat((v*(angular*confidence/length)[...,None],-confidence[...,None]),-1)

