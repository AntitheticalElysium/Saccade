"""After the endpoint. Characterise the teaching distribution and local sensitivity of the fitted score.
No gradient through parameters or new objectives. Derivatives are in the physical output units.
"""
from startup import *
import score17 as S, replay17 as R, metrics17 as J, selection17 as SEL


def expected():
    # Each lane sees 160000 frames. Every maze has 1001 frames, ts=0 is not a target.
    seen=np.bincount(np.arange(160000)%CAP,minlength=CAP)[1:]*16
    t=np.arange(1,CAP)
    out={}
    for k in (1,2,5,9,17,33,64,128,256,512):
        fixed=1+np.sum(np.array([1,2,4,8,16])>=k)
        at_least=(t>=k)*(fixed+4*(t+1-k)/t+4*(1.-np.log(k)/np.log1p(t)))
        n=np.dot(seen,at_least)
        out[k]=dict(expected=float(n),fraction=float(n/(14*seen.sum())))
    assert out[1]["fraction"]==1.0
    return out


def measure(e):
    poor=R.fetch(2500,"poor",e)
    clean=R.fetch(2500,"clean",e)
    (gt,d,inst,step),truth,motion=S.baseline(e,"poor")
    t=SEL.DATES
    x=poor["ages"][:,:,1].astype(float)
    z=clean["ages"][:,:,1].astype(float)
    sig=np.exp(x[...,4:6])
    u,v=np.moveaxis((x[...,:2]-truth[...,:2])/sig,-1,0)
    rho=x[...,6]
    w=(v-rho*u)/(1.-rho**2)
    q=u*u+(v-rho*u)*w
    dmu=7./(5.+q)*J.norm(np.stack([u-rho*w,w],-1)/sig)/3.
    dyaw=np.expm1(x[...,7])*np.abs(x[...,3]*truth[...,2]-x[...,2]*truth[...,3])/3.
    delta=x[...,:2]-z[...,:2]
    step_noise=motion[...,:2]-truth[...,:2]
    values=dict(location=dmu,heading=dyaw,newsensor=J.norm(delta),
                noisy_difference=J.norm(step_noise),clean_distance=J.norm(z[...,:2]-truth[...,:2]),
                noisy_distance=J.norm(x[...,:2]-truth[...,:2]),
                projected_change=(delta*step_noise).sum(-1),amount=(step_noise**2).sum(-1))
    row={}
    for i,lag in enumerate(SEL.TAGS):
        valid=t>=(lag if lag!="first" else 1)
        for key,vector in values.items():
            s=vector[:,i][valid]
            row[f"{lag}.{key}"]=(s.sum(),len(s))
    return row


def check():
    import relation17 as head
    g=torch.Generator().manual_seed(159)
    y=torch.randn(80,3,generator=g)
    theta=torch.randn(80,generator=g,requires_grad=True)
    x=torch.randn(80,2,generator=g,requires_grad=True)
    code=head.pack(torch.randn(80,7,generator=g))
    pred=torch.cat([x,torch.stack([theta.cos(),theta.sin()],1),code[:,4:]],1)
    dxy,da=torch.autograd.grad(head.nll(pred,y).sum(),(x,theta))
    sig=pred[...,4:6].exp()
    u,v=((pred[...,:2]-y[...,:2])/sig).unbind(-1)
    rho=pred[...,6]
    w=(v-rho*u)/(1.-rho**2)
    q=u*u+(v-rho*u)*w
    manual=(7./(5.+q)/3.)[:,None]*torch.stack([u-rho*w,w],-1)/sig
    torch.testing.assert_close(manual,dxy)
    torch.testing.assert_close(torch.expm1(pred[...,7])*torch.sin(theta-y[...,2])/3.,da)


if __name__=="__main__":
    check()
    ages=expected()
    rows=[measure(e) for e in SEL.selected(D.load_split(cfg17()))]
    result=S.stats(rows,[(f"{k}.slope",f"{k}.projected_change",f"{k}.amount","over") for k in SEL.TAGS])
    save("response",dict(training=ages,signals=result))
    print(ages)
    for k in SEL.TAGS:
        print(k,*(round(result[f"{k}.{metric}"]["mean"],5) for metric in ("location","heading","clean_distance","noisy_distance","newsensor","noisy_difference","slope")))

