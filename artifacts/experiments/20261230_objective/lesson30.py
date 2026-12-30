"""A single loss-side intervention. All maps, parameters and sensory paths stay in AP1.7."""
from objective_base import *

TEACH=S.teach


def predict(net,b,refs,lag):
    """Retain the exact forward code of the official spatial head and expose the last affine's input."""
    seen=[]
    l=net.space.out[-1]
    handle=l.register_forward_hook(lambda layer,x,y:seen.append((x[0],y)))
    try:
        out=net.space(b,refs,lag)
    finally:
        handle.remove()
    assert len(seen)==1
    return out,*seen[0]


def private_distribution(net,estimate,shared):
    # The 3 scale/correlation rows see exactly the same features. Their direct likelihood
    # gradients stop at their own rows. Keep a full matrix multiplication for rounding parity.
    private=S.pack(net.space.out[-1](shared.detach()))
    return torch.cat([estimate[...,:4].detach(),private[...,4:7],estimate[...,7:].detach()],-1)


def targets(t,truth,refdata,pasttruth,n,gen):
    lag=S.samples(t["ts"],n,gen)
    j=S.indices(t["ts"],lag)[:,P:]
    ref=batch_take(refdata,j)
    y=S.relative(truth[:,P:,None],batch_take(torch.cat((pasttruth,truth[:,P:]),1),j))
    ok=(t["valid"][:,P:] & ~t["first"][:,P:]).float()
    return lag[:,P:],ref,y,ok


def components(net,b,ref,lag,y,extra=True):
    out,h,z=predict(net,b,ref,lag)
    sx,rot,_=S.nll(out,y,True)
    var=private_distribution(net,out,h)
    private=S.nll(var,y,True)[0]
    mse=.5*(out[...,:2]-y[...,:2]).square().sum(-1)
    pieces=dict(joint=sx,angle=rot,private=private,mse=mse)
    if extra:
        center=S.nll(torch.cat([out[...,:2],out[...,2:].detach()],-1),y,True)[0]
        spread=S.nll(torch.cat([out[...,:2].detach(),out[...,2:]],-1),y,True)[0]
        # Independent physical derivatives at a frozen direction or concentration.
        k=out[...,7].expm1()
        dot=out[...,2]*y[...,2].cos()+out[...,3]*y[...,2].sin()
        directional=k.detach()*(1-dot)
        concentration=math.log(2*math.pi)+torch.special.i0e(k).log()+k*(1-dot.detach())
        pieces.update(center=center,spread=spread,directional=directional,concentration=concentration)
    return pieces,out,h,z


def reduce(cost,ok):
    return (cost.mean(-1)*ok).sum()/ok.sum().clamp_min(1)/3.


def objective(gain,stats,mode="split"):
    def changed(net,state,prior,t,truth,refdata,pasttruth,n,gen):
        lag,ref,y,ok=targets(t,truth,refdata,pasttruth,n,gen)
        losses=[]
        for k,b in enumerate((prior[:,P:],state)):
            z,_,_,_=components(net,b,ref,lag,y,extra=False)
            if mode=="split":
                loss=gain*z["mse"]+z["private"]+z["angle"]
            elif mode=="same":
                loss=z["joint"]+z["angle"]
            else:
                raise ValueError(mode)
            losses.append(reduce(loss,ok))
            stats.append(torch.stack([reduce(x.detach(),ok) for x in
                                      (z["joint"]+z["angle"],z["joint"],z["angle"],z["mse"])]))
        return losses
    return changed


@contextmanager
def apply(mode,gain):
    stats=[]
    with patch.object(S,"teach",objective(gain,stats,mode)):
        yield stats

