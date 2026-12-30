"""Synthetic positive, null and permutation checks. No fit or evaluation result is taken from this test."""
from objective_base import *
import eye_fit30 as EV
import eye_grade30 as EG
import eye_capture30 as EC


def check():
    torch.manual_seed(461)
    n=96*15
    signal=torch.randn(n,49)
    y=torch.stack([signal+.3*torch.randn(n,49),signal],-1)
    lag=torch.randn(n,49,2,6,8)
    z=torch.randn(n,49,2,len(EC.FIELDS))
    z[...,0]=-signal[...,None]
    z[...,2]=-signal[...,None]+.1*torch.randn(n,49,2)
    d=dict(z=z,y=y,scale=torch.ones(n,2),lag=lag,site=torch.randint(64,1000,(n,)),reward=torch.zeros(n))
    p=signal.softmax(-1).double().numpy()[None]
    uniform=np.full_like(p,1/49)
    responses=dict(original=uniform,space=np.repeat(p,3,axis=0),predict=np.repeat(uniform,3,axis=0),unpaired=np.repeat(p[...,::-1],3,axis=0))
    stats,delta,values=EG.evaluate(d,responses,EV.SEEDS)
    assert stats["space_vs_predict.likelihood"]["lo"]>.85
    assert abs(stats["original.likelihood"]["mean"])<1.e-6
    assert stats["space_vs_unpaired.likelihood"]["lo"]>.85
    assert stats["oracle.m"]["mean"]>stats["space.m"]["mean"]
    # Same original fields and coefficient. All real channels are trainable.
    cfg=cfg17()
    world=W.model(cfg)
    f=world.denoiser.place.fields
    w=Eye.width(f)
    u=48
    feats=dict(x=torch.randn(u,49,512).half(),key=torch.randn(u,16,120).half(),
               raw=torch.randn(u,16,w).half(),age=torch.randint(-1,500,(u,16)).short())
    labels=EV.directions(EV.labels(d)[:u])
    out={}
    for kind in EV.KINDS:
        trained,weights,logs,stamp,h=EV.one(EV.SEEDS[0],kind,cfg,f,torch.zeros(512),torch.ones(512),feats,labels[kind],feats,n=5)
        if not out:
            base=weights
            draw=stamp
        assert draw==stamp and all(torch.equal(base[k],v) for k,v in weights.items())
        assert not trained.search.wish.weight.grad.isnan().any()
        out[kind]=float(np.abs(h[...,2]).max())
    assert out["predict"]==0 and min(out[n] for n in ("space","distance","unpaired"))>0
    print(stats["space_vs_predict.likelihood"],out)
    report("eye_recovery",dict(synthetic_teacher=stats["space_vs_predict.likelihood"],uniform=stats["original.likelihood"],third_row=out))


if __name__=="__main__":
    assert not GPU
    check()
