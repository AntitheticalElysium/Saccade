import torch

from saccade import train as TR
from saccade.model import G, N, Denoiser, Record, shortcut_loss
from saccade.record_feedback import paired_prediction, replace_latest


def test_latest_read_matches_explicit_scan_and_respects_reset():
    cfg={"record":{"modes":32,"dt":.03125},
         "perception":{"periphery":{"token_dim":16},"fovea":{"token_dim":64}}}
    rec=Record(cfg)
    generator=torch.Generator().manual_seed(122509)
    x=torch.randn(2,7,N,16,generator=generator)
    delta=torch.randn(x.shape,generator=generator)*.03
    first=torch.zeros(2,7,dtype=torch.bool)
    first[:,0]=True
    first[1,4]=True
    episode=first.cumsum(1)
    valid=torch.ones_like(first)
    valid[0,6]=False
    chosen=torch.ones(2,6,dtype=torch.bool)
    chosen[1,2]=False
    history,carry=rec.scan(x,first,rec.zero(2))
    patched=replace_latest(rec,history,delta,first,valid,episode,chosen)
    torch.testing.assert_close(history[:,0],patched[:,0],rtol=0,atol=0)
    for i in range(1,x.shape[1]):
        _,state=rec.scan(x[:,i-1:i]+delta[:,i-1:i],first[:,i-1:i],history[:,i-1])
        link=valid[:,i]&valid[:,i-1]&~first[:,i]&chosen[:,i-1]
        expected=torch.where(link[:,None,None],state[:,0],history[:,i])
        torch.testing.assert_close(patched[:,i],expected,atol=2e-7,rtol=2e-6)
    _,exact_carry=rec.scan(x,first,rec.zero(2))
    torch.testing.assert_close(carry,exact_carry,rtol=0,atol=0)


@torch.no_grad()
def test_paired_teacher_reads_past_and_never_its_real_target():
    cfg=TR.load_cfg()
    cfg.pop("memory",None)
    cfg.pop("record",None)
    cfg["denoiser"].update(width=32,heads=2,cond_channels=32,mlp_hidden=64,layers=4,temporal_every=2)
    torch.manual_seed(122510)
    den=Denoiser(cfg).eval()
    for b in den.blocks:
        b.mod.bias.normal_(std=.15)
    for out in den.out:
        out.weight.normal_(std=.15)
    frames=6
    x=(torch.randn(1,frames,N,den.inp[0].in_features),torch.randn(1,frames,G,den.inp[1].in_features),
       torch.randn(1,frames,den.inp[2].in_features))
    action=torch.zeros((1,frames),dtype=torch.long)
    memory=torch.randn(1,frames,den.K,den.W)
    fix=torch.full((1,frames,2),4,dtype=torch.long)
    episode=torch.ones_like(action)
    valid=torch.ones_like(action,dtype=torch.bool)
    args=action,memory,fix,episode,valid
    torch.manual_seed(122511)
    a=paired_prediction(den,x,args,7,3.)
    other=tuple(y.clone() for y in x)
    other[0][:,2:]+=1.8
    torch.manual_seed(122511)
    b=paired_prediction(den,other,args,7,3.)
    torch.testing.assert_close(a[:,:3],b[:,:3],rtol=0,atol=1e-6)
    assert float((a[:,3]-b[:,3]).abs().max())>.0001


def test_coupled_shortcut_uses_its_own_context_in_all_three_passes():
    class Capture:
        k_max=4

        def __init__(self):
            self.trace=[]

        def __call__(self,x,code,action,memory,fix,episode,valid):
            self.trace.append((x[0],memory[1]))
            return tuple(.5*z for z in x)

    cfg={"record":{"modes":4,"dt":.03125},
         "perception":{"periphery":{"token_dim":1},"fovea":{"token_dim":1}}}
    rec=Record(cfg)
    den=Capture()
    gen=torch.Generator().manual_seed(122899)
    truth=(torch.randn(2,4,N,1,generator=gen),torch.randn(2,4,G,1,generator=gen),torch.randn(2,4,1,generator=gen))
    noise=tuple(torch.randn(x.shape,generator=gen) for x in truth)
    start=torch.tensor([[True,False,True,False],[True,False,False,False]])
    episode=start.cumsum(1)
    valid=torch.ones_like(start)
    raw=rec.scan(truth[0],start,rec.zero(2))[0]
    boot=torch.tensor([True,False])
    level=(torch.zeros((2,4),dtype=torch.long),torch.ones((2,4),dtype=torch.long))
    shortcut_loss(den,truth,torch.zeros_like(episode),(torch.zeros(2,4,1),raw),torch.zeros(2,4,2),
                  episode,valid,{"k_max":4,"ramp":[.9,.1]},boot,True,levels=(level,level),noise=noise,
                  record_context=(rec,start))
    assert len(den.trace)==3
    for seen,record in den.trace:
        for i in range(1,4):
            n=seen.shape[0]
            expected=rec.scan(seen[:,i-1:i],start[:n,i-1:i],raw[:n,i-1])[1][:,0]
            expected=torch.where(start[:n,i,None,None],raw[:n,i],expected)
            torch.testing.assert_close(record[:,i],expected,atol=2e-7,rtol=3e-6)
