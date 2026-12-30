"""Check causal targets and units against an independent measurement. CPU only, before collecting new labels."""
from objective_base import *
from eye_capture30 import answers,universal,measures
import types


@torch.no_grad()
def proof():
    # Two examples, references in this block and in the preceding history.
    k=320
    t=torch.arange(k-P,k+T)[None].expand(2,-1)
    r,tm=torch.arange(2),torch.tensor([P,P+47])
    a=types.SimpleNamespace(refs=torch.randn(2,CAP+T,256))
    m=torch.randn(2,49,2,256)
    true=torch.randn(2,CAP,3)
    truth_n=true.numpy()
    seed=17123
    class Ideal(nn.Module):
        def forward(self,b,ref,lags):
            current=t[r,tm]
            ref_time=current[:,None,None,None]-lags[:,:,:1]
            dest=current[:,None,None]+torch.arange(2)[None,None]
            prev=true[r[:,None,None,None],ref_time]
            now=true[r[:,None,None],dest][:,:,:,None]
            p=S.relative(now,prev)
            q=torch.cat([p[...,:2],torch.cos(p[...,2:]),torch.sin(p[...,2:]),p.new_zeros(*p.shape[:-1],4)],-1)
            return q.expand(-1,49,-1,-1,-1)

    out,age=answers(types.SimpleNamespace(cfg=cfg17(),space=Ideal()),a,{"ts":t},r,tm,m,true,seed)
    assert float(out[...,2].abs().max())==0
    assert float(out[...,3].abs().max())<.0001
    assert not (out-out[:,:1]).any()
    model=S.Spatial().eval()
    state=types.SimpleNamespace(cfg=cfg17(),space=model)
    v,w=answers(state,a,{"ts":t},r,tm,m,true,seed)
    rv,rw=answers(state,a,{"ts":t},r,tm,m.flip(1),true,seed)
    torch.testing.assert_close(v,rv.flip(1),rtol=0,atol=0)
    torch.testing.assert_close(w,rw.flip(1),rtol=1e-6,atol=1e-5)
    # Alter all current or future reference records, and later labels after the predicted step.
    changed=types.SimpleNamespace(refs=a.refs.clone())
    labels=true.clone()
    for i,j in enumerate(tm):
        changed.refs[i,CAP+j-P:]=torch.randn_like(changed.refs[i,CAP+j-P:])*100
        changed.refs[i,k:CAP]=torch.randn_like(changed.refs[i,k:CAP])*100
        labels[i,t[i,j]+2:]=torch.randn_like(labels[i,t[i,j]+2:])*100
    vv,ww=answers(state,changed,{"ts":t},r,tm,m,labels,seed)
    assert torch.equal(vv,v) and torch.equal(ww,w)
    # Compare the physical label for each fixed anchor in both sample rows.
    maximum=0.
    for i,j in enumerate(tm):
        f=int(t[i,j])
        for d in (0,1):
            for n,l in enumerate([1,4,16,64,256,f]):
                goal=MET.relative(truth_n[i,f-l],truth_n[i,f+d])
                idx=f-l
                token=idx if idx<k else CAP+idx-k
                source=a.refs[i,token,None].expand(49,1,256)
                z=model(m[i,:,d],source,torch.full((49,1),l+d))[:,0].numpy()
                target=MET.errors(z.astype(float),np.broadcast_to(goal.astype(float),(49,4)))
                for which,vv in enumerate(("nll","m","deg")):
                    maximum=max(maximum,float(np.max(np.abs(w[i,:,d,n,which].numpy()-target[vv]))))
    assert maximum<.001,maximum
    report("eye_proof",dict(oracle_distance=float(out[...,2].abs().max()),
                            oracle_angle=float(out[...,3].abs().max()),
                            largest_unit_gap=maximum,reversed_fixed_angle_max=float((w-rw.flip(1)).abs().max()),main_reverse_exact=True,future_change_exact=True))
    print("correct all anchors",maximum)


if __name__=="__main__":
    torch.manual_seed(1731)
    assert not GPU
    proof()
