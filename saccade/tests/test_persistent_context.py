from types import SimpleNamespace

import torch

from saccade import model as M, train as TR
from saccade.persistent_context import PARTS, advance, empty


def test_committed_tokens_and_their_record_survive_overlapped_chunks():
    cfg={"record":{"modes":4,"dt":.03125},
         "perception":{"periphery":{"token_dim":1},"fovea":{"token_dim":1}}}
    den=SimpleNamespace(inp=[SimpleNamespace(in_features=1) for _ in PARTS])
    model=SimpleNamespace(record=M.Record(cfg),denoiser=den)
    n,prefix=2,2
    state=empty(model,n,prefix,torch.device("cpu"))
    gen=torch.Generator().manual_seed(122967)
    x0=(torch.randn(n,9,M.N,1,generator=gen),torch.randn(n,9,M.G,1,generator=gen),torch.randn(n,9,1,generator=gen))
    first=torch.zeros((n,9),dtype=torch.bool)
    first[:,0]=True
    first[1,5]=True
    fix=torch.ones(n,9,2,dtype=torch.long)
    shortcut={"k_max":8,"context_signal":7}

    torch.manual_seed(122968)
    a,_,carry=advance(model,tuple(x[:,:6] for x in x0),fix[:,:6],first[:,:6],prefix,state,shortcut)
    # The replayed pixel features can change after an optimizer update. Those
    # frames were committed before the update, so both readers use the saved tokens.
    x1=tuple(torch.cat((x[:,4:6]+10,x[:,6:]),1) for x in x0)
    b,actual,last=advance(model,x1,fix[:,4:],first[:,4:],prefix,carry,shortcut)
    for old,new in zip(a,b):
        torch.testing.assert_close(old[:,-prefix:],new[:,:prefix],rtol=0,atol=0)
    all_context=torch.cat((a[0],b[0][:,prefix:]),1)
    matches,after=model.record.scan(all_context,first,state["noisy"])
    torch.testing.assert_close(actual,matches[:,4:],atol=2e-7,rtol=1e-6)
    torch.testing.assert_close(last["noisy"],after[:,6],atol=2e-7,rtol=1e-6)
    raw=model.record.scan(x0[0],first,state["raw"])[0]
    assert float((actual[0,-1]-raw[0,-1]).abs().max())>.001


def test_fixed_context_queries_match_streaming_and_keep_context_gradients():
    cfg=TR.load_cfg()
    cfg.pop("memory",None)
    cfg.pop("record",None)
    cfg["denoiser"].update(width=32,heads=2,cond_channels=32,mlp_hidden=64,layers=4,temporal_every=2)
    torch.manual_seed(122969)
    den=M.Denoiser(cfg)
    for b in den.blocks:
        b.mod.bias.data.normal_(std=.15)
    for out in den.out:
        out.weight.data.normal_(std=.1)
    frames=5
    def percept():
        return (torch.randn(1,frames,M.N,den.inp[0].in_features),torch.randn(1,frames,M.G,den.inp[1].in_features),
                torch.randn(1,frames,den.inp[2].in_features))

    c,q=percept(),percept()
    c[0].requires_grad_(True)
    action=torch.zeros(1,frames,dtype=torch.long)
    history=torch.randn(1,frames,den.K,den.W)
    fix=torch.full((1,frames,2),4,dtype=torch.long)
    episode=torch.tensor([[1,1,1,2,2]])
    valid=torch.ones_like(episode,dtype=torch.bool)
    cc=torch.ones_like(episode)
    cq=(cc+1,cc+2)
    args=action,history,fix,episode,valid
    den.checkpoint=True
    bank=den.context_bank(c,cc,*args)
    predicted=den.query_context(q,cq,*args,bank)
    with torch.no_grad():
        for a,b in zip(predicted,den.estimate(c,q,(cc,cq),*args)):
            torch.testing.assert_close(a,b,rtol=2e-5,atol=2e-5)
        cache=den.new_cache()
        for i in range(frames):
            if i==3:
                cache=den.new_cache()
            step=lambda z:z[:,i:i+1]
            y,_=den.step(tuple(step(z) for z in q),tuple(step(z) for z in cq),step(action),step(history),step(fix),cache)
            for whole,one in zip(predicted,y):
                torch.testing.assert_close(step(whole),one,rtol=2e-5,atol=2e-5)
            _,kv=den.step(tuple(step(z) for z in c),step(cc),step(action),step(history),step(fix),cache)
            cache=den.commit(cache,kv)
    predicted[0][:,2].square().mean().backward()
    assert c[0].grad[0,:2].abs().sum()>0
    assert c[0].grad[0,2:].abs().sum()==0
