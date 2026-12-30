"""Verify production scoring functions using known responses. No learned weights or measured scores."""
from startup import *
from unittest.mock import patch
from tempfile import TemporaryDirectory
import score17 as S
import detail17 as Details
import selection17 as SEL
import replay17 as R
import looktest17 as L
import senses, metrics17 as J
import pictures17 as Q


def known(e,rng):
    (gt,d,inst,step),truth,_=S.baseline(e,"poor")
    age=np.stack([truth,truth],axis=-2)
    def complete(x):
        return np.concatenate([x,np.broadcast_to([0,0,0,2.],(*x.shape[:-1],4))],axis=-1)
    src,cell,at,dest=SEL.maps(e).T
    rays=J.relative(gt[src],gt[at])
    pairs=SEL.slices(e)
    date=np.stack((pairs["cut"]-1,pairs["cut"],pairs["q"]),axis=-1)
    rel=J.relative(gt[pairs["s"]][:,None,:,:],gt[date][:,:,None,:])
    return dict(ages=complete(age),rays=complete(np.stack([rays,rays],axis=-2)),
                previous=complete(J.relative(gt[src],gt[at-1])),
                pair=complete(np.stack([rel,rel],axis=-2)),reward_logp=np.zeros(CAP),reward_prob=np.zeros(CAP),
                weights=np.zeros((3,125,4,4)),share=np.zeros((3,125,4,13)),return_attention=np.zeros((3,len(rays),2,4)))


def report():
    rng=np.random.default_rng(7116)
    eps=SEL.selected(D.load_split(cfg17()))
    fake={ep:known(ep,rng) for ep in eps}
    get=lambda a,b,e:fake[e]
    with patch.object(R,"fetch",get):
        y=S.panel(0,["step_poor","poor","off"])
        data=Details.analyze(0,"poor",eps)
    assert y["poor"]["age.256.post.m"]["mean"]<.00001
    assert y["poor"]["pair.late"]["mean"]<.00001
    assert y["poor"]["ray.post.hit"]["mean"]>.995
    assert y["paired"]["off.minus_live.age.256.post.m"]["mean"]==0
    assert data["triangle.change"]["mean"]<.00001
    assert y["paired"]["poor.minus_sensor.age.256.post.m"]["hi"]<0
    checks=dict(truth_pose=y["poor"]["age.256.post.m"],truth_pairs=y["poor"]["pair.late"],
                truth_reprojection=y["poor"]["ray.post.hit"],triangle=data["triangle.change"])
    with TemporaryDirectory(dir=RUN) as tmp:
        # Run the entire reports code without emitting dummy scores into a real results folder.
        pred=rng.normal(size=(96,15,49,2))
        clean=np.stack((pred,np.zeros_like(pred),-pred),2)
        np.savez(Path(tmp)/"g00.npz",pred=clean,y=pred,age=np.ones((96,15)),scale=np.ones((96,15,2)),temperature=1.)
        out={}
        with patch.object(L,"DEST",Path(tmp)),patch.object(L,"save",lambda n,d:out.update(d)):
            L.report()
        assert out["normal.combined"]["lo"]>0 and out["off.combined"]["mean"]<1.e-6 and out["shuffle.combined"]["hi"]<0
        checks["eye_teacher_test"]={k:out[k+".combined"]["mean"] for k in L.OPTIONS}
    save("judge_recovery",checks)
    print("known controls",checks)


def test_return_shape():
    e=SEL.selected(D.load_split(cfg17()))[0]
    src,cell,at,dest=SEL.maps(e).T
    k=at[0]//T
    m=64*k-1
    j=torch.arange(m)
    born=torch.cat([j,j.repeat_interleave(81)])[None]
    assert (at//T==k).any()
    # A constant fictional distribution gives exactly unit enrichment and zero event change.
    a=torch.ones(1,1,4,1).expand(1,T,4,born.numel())
    import types
    core=types.SimpleNamespace(q=[])
    with R.Inspect(core,"poor",[e]) as read:
        read.tick=k*T
        core.trace(0,a,born,None)
        value=read.returns[0,0][0]
        print("neutral_enrichment",value.shape,value.mean())
        torch.testing.assert_close(value,torch.ones_like(value))


if __name__=="__main__":
    assert not GPU
    test_return_shape()
    report()
