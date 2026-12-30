"""CPU shakedown of evaluation only. Untrained network, training examples and mathematical controls."""
from startup import *
import senses, torch, relation17 as S
import replay17 as R
import pictures17 as Q
import selection17 as SEL
import world17 as W
from unittest.mock import patch
import metrics17 as J


def numeric():
    d=torch.randn(3,141,3)*.13
    path=torch.from_numpy(senses.reference(d.numpy()))
    t=torch.randint(6,140,(3,12))
    s=torch.randint(0,5,(3,7))
    last=S.relative(batch_take(path,t),batch_take(path,t-1))
    code=torch.cat([last[...,:2],last[...,2:].cos(),last[...,2:].sin()],-1)
    z=Q.path_override(path,t,s,code)
    y=J.relative(batch_take(path,s).numpy()[:,None],batch_take(path,t).numpy()[:,:,None])
    d1=float(np.abs(y-z.numpy()).max())
    q=t[:,:,None]-torch.arange(1,5)
    z=Q.path_override(path,t,q,code)
    y=J.relative(batch_take(path,q).numpy(),batch_take(path,t).numpy()[:,:,None])
    d2=float(np.abs(y-z.numpy()).max())
    assert max(d1,d2)<1.e-5
    return d1,d2


@torch.no_grad()
def main():
    assert not GPU
    out={"path_max":numeric()}
    cfg=cfg17()
    cfg["ap17"].update(old_frames=16,per_frame=3)
    net=W.model(cfg).eval().requires_grad_(False)
    net.denoiser.place.gate[0].fill_(.1)
    # Zero outputs at birth make a sensitivity control impossible. Excite the disposable head.
    net.denoiser.out[0].weight.normal_(0.,.03)
    eps=D.load_split(cfg)["train"][:1]
    rng=np.random.default_rng([0,eps[0].shard,eps[0].slot])
    x=np.stack([D.fixation_prior(rng,()) for _ in range(CAP)])
    sel=senses.recorded(eps,64,"poor",seed=0)[0]
    assert np.array_equal(x[56:128],sel["fixation"][0])
    live=W.initial(net,1)
    def dummy(p,v):
        return p[...,:1].expand(*p.shape[:-1],27)
    g=Q.Grader(net,dummy,0,eps,batch=1)
    with R.Inspect(net.belief.recollection,"poor") as fields:
        for j in (0,64):
            t,y=senses.tensors(senses.recorded(eps,j,"poor",seed=0))
            a=W.forward(net,t,live,j)
            M.place_context(net.denoiser,a.x0,t["prev_action"],a.memory,t["fixation"],t["episode"],t["valid"],a.pos,a.draw,cfg,W.dice(1))
            if j:
                # Only fake frame numbers and no labels in this CPU test.
                kinds=np.zeros((1,81),int)
                with patch.object(Q,"frames",lambda:{0:(np.array([85]),kinds)}):
                    g(eps,j,t,live,a,j)
            live.accept(a,t)
        assert all(len(v)==2 for v in fields.mass.values())
    z=Q.compact(g.data)
    assert all(len(r)==81 and np.isfinite(r).all() for r in z.values())
    out["finite_columns"]=list(z)
    # No fixed camera or learned answer should be supplied to the control.
    assert np.max(np.abs(z["own.error"]-z["none.error"]))>0
    print("screen",list(z),flush=True)
    eps=SEL.selected(D.load_split(cfg))
    rand=torch.randn(4,CAP,256)
    answers=R.collect_answers(net,rand,rand,eps[:4])
    out["shapes"]=[{k:v.shape for k,v in a.items()} for a in answers]
    for a in answers:
        assert all(np.isfinite(x).all() for x in a.values())
    print(out["shapes"])
    save("judges_smoke",out)


if __name__=="__main__":
    with runtime():
        main()
