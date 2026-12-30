"""Compatibility checks on one first-interval checkpoint, with only TRAIN recordings, on CPU."""
from startup import *
from unittest.mock import patch
import world17 as W, replay17 as R, relation17 as S
import senses
import eye17 as Eye


@torch.no_grad()
def check():
    net,eye,sha=R.load(250)
    history=[]
    estimates=[]
    # Same code path as grading. Reader eligibility and query coverage in the first blocks.
    def visit(eps,k,t,live,a,seed):
        history.append(dict(prior=a.prior[:,P:],post=a.state))
        estimated=a.now.moments(net.denoiser.place.fields)["where"]
        estimates.append(estimated)
        if k==64:
            # Every previous patch of every mature moment is a candidate this time.
            bank=a.before[-1]
            assert (bank.born>=0).sum().item()==63*82
            assert bank.born.max().item()==62
            v=torch.bincount(bank.born.flatten())
            assert (v==82).all()
            # Pre-look policy should be uniform before the first eye update.
            key,raw,age=Eye.contents(net,t,live.book,torch.tensor([0]),torch.tensor([40]),seed)
            x=torch.randn(1,49,512)
            assert eye(x,key,raw,age.long()).abs().max()==0
    episode=D.load_split(net.cfg)["train"][:1]
    with patch.object(R,"CAP",128):
        result,_=R.play(net,episode,"normal",visit,skip_answers=True)
    prior=torch.cat([x["prior"] for x in history],1)
    post=torch.cat([x["post"] for x in history],1)
    expected=torch.cat(estimates,1)
    days=ids(128,post)[None]
    got=R.ask_at(net,prior,post,days,torch.zeros_like(days[...,None]),post)
    error=float(np.max(np.abs(got[:,1:,0,1]-expected[:,1:].numpy())))
    # Some sums differ at the last bit depending on the chunking of the GEMM.
    print("max error vs online post",error)
    assert error<1.e-4
    print("128-frame equivalent, all patches, fresh eye and scorer checked")
    save("sanity",dict(checkpoint=sha,archive=63*82,position_max=error,pre_teaching_logit=0.))


if __name__=="__main__":
    assert not GPU
    with runtime():
        check()
