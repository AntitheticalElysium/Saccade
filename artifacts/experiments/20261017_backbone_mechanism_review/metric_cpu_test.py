"""Tiny CPU mathematical checks; no production model, source fitting or GPU."""
import json
from pathlib import Path

import torch
from torch.nn import functional as F

import metric_cpu as M


def fixture():
    g=torch.Generator().manual_seed(2026111301)
    p,n,d=3,5,7
    layer=torch.randint(16,(n,63),generator=g)
    tile=torch.randint(17,(n,63),generator=g)
    group=tile*4+(layer&3);position=group*63+torch.arange(63)[None]
    full=tile*16+layer;fullpos=full*63+torch.arange(63)[None]
    nonplayer=torch.arange(63)!=31
    src=torch.stack([M._sources(0,1).clamp_min(0),M._sources(1,0).clamp_min(0),M._sources(0,-1).clamp_min(0)])
    mask=torch.zeros(p,63,dtype=torch.bool);mask[0,:7]=True;mask[1,10:39]=True;mask[2,2:61]=True
    mask[:,31]=False
    panel=dict(pair_indices=torch.arange(2*p).reshape(p,2),static_indices=torch.arange(2*p,2*p+n),
               pair_sources=src,pair_mask=mask,pair_mob_mask=mask&((torch.arange(63)[None]%3)==0),
               content_groups=group,position_groups=position,
               content_counts=torch.bincount(group.flatten(),minlength=68),
               position_counts=torch.bincount(position.flatten(),minlength=68*63),
               static_labels=torch.stack([(layer&1)>0,(layer&2)>0],-1),
               full_content_groups=full,full_position_groups=fullpos,nonplayer_mask=nonplayer,
               full_content_counts=torch.bincount(full[:,nonplayer].flatten(),minlength=17*16),
               full_position_counts=torch.bincount(fullpos[:,nonplayer].flatten(),minlength=17*16*63))
    tokens=torch.randn(2*p+n,81,d,dtype=torch.float64,generator=g)
    return panel,tokens,g


def direct_legacy(raw,panel,W,dtype):
    z=F.layer_norm(raw.to(dtype),(raw.shape[-1],))[:,:63]
    num=den=0.
    for pair,s,mask in zip(panel['pair_indices'],panel['pair_sources'],panel['pair_mask']):
        a,b=z[pair[0]],z[pair[1]]
        num=num+(b[mask]-a[s][mask]).square().sum()
        den=den+(b[mask]-a[mask]).square().sum()
    x=z[panel['static_indices']].reshape(-1,z.shape[-1])
    def rss(group,G):
        count=torch.zeros(G,dtype=dtype).index_add(0,group,torch.ones(len(group),dtype=dtype))
        total=torch.zeros(G,x.shape[-1],dtype=dtype).index_add(0,group,x)
        return -(total.square().sum(-1)/count.clamp_min(1)).sum()
    tss=x.square().sum()-x.sum(0).square().sum()/len(x)
    a3=(rss(panel['content_groups'].flatten(),68)-rss(panel['position_groups'].flatten(),68*63))/tss
    y=panel['static_labels'].reshape(-1,2).to(dtype)
    probe=(torch.cat([x,torch.ones(len(x),1,dtype=dtype)],1)@W-y).square().mean()
    return dict(A1=num/den,A3=a3,probe=probe)


def main():
    torch.set_num_threads(2)
    panel,tokens,g=fixture();result={}
    for dtype in (torch.float32,torch.float64):
        native=tokens.to(dtype).requires_grad_(True)
        metrics,W,parts=M.metrics_from_tokens(native,panel,metric_dtype=dtype)
        reference=direct_legacy(native,panel,W,dtype)
        errors={n:abs(float(metrics[n]-reference[n])) for n in reference}
        assert max(errors.values())<1e-6
        for n in reference:
            a=torch.autograd.grad(metrics[n],native,retain_graph=True)[0]
            b=torch.autograd.grad(reference[n],native,retain_graph=True)[0]
            assert torch.allclose(a,b,atol=1e-7,rtol=1e-5)
        result[str(dtype)+'_legacy_value_errors']=errors
    # Every primary/sensitivity derivative, with a held-fixed ridge, by central difference.
    got=M.token_metric_gradients(tokens,panel,device='cpu',metric_dtype=torch.float64)
    direction=torch.randn(tokens.shape,dtype=torch.float64,generator=g);direction/=direction.norm()
    eps=1e-4
    plus=M.metrics_from_tokens(tokens+eps*direction,panel,got['ridge'],metric_dtype=torch.float64)[0]
    minus=M.metrics_from_tokens(tokens-eps*direction,panel,got['ridge'],metric_dtype=torch.float64)[0]
    fd={}
    for name in got['gradient_names']:
        numerical=float((plus[name]-minus[name])/(2*eps));analytic=float((got['gradients'][name]*direction).sum())
        error=abs(numerical-analytic);assert error<1e-8
        assert float(got['gradients'][name][:,63:].abs().max())==0
        fd[name]=dict(central_difference=numerical,analytic=analytic,absolute_error=error)
    result['frozen_ridge_directional_derivatives']=fd
    # Pair-only changes cannot refit the mob probe: the ridge uses static FIT rows only.
    changed=tokens.clone();changed[:6]+=torch.randn(changed[:6].shape,dtype=torch.float64,generator=g)*3
    w_changed=M.metrics_from_tokens(changed,panel,metric_dtype=torch.float64)[1]
    assert torch.equal(got['ridge'],w_changed)
    result['ridge_uses_static_slots_only']=True
    # Compare all-frame toy-encoder parameter gradient with summed2-frame VJPs.
    inputs=torch.randn(len(tokens),81,4,dtype=torch.float64,generator=g)
    w=torch.randn(4,7,dtype=torch.float64,generator=g,requires_grad=True)
    b=torch.randn(7,dtype=torch.float64,generator=g,requires_grad=True)
    raw=inputs@w+b
    cache=raw.detach()
    cg=M.token_metric_gradients(cache,panel,metric_dtype=torch.float64)
    direct=M.metrics_from_tokens(raw,panel,cg['ridge'],metric_dtype=torch.float64)[0]
    streamed={}
    for name in cg['gradient_names']:
        full=torch.autograd.grad(direct[name],(w,b),retain_graph=True)
        total=[torch.zeros_like(w),torch.zeros_like(b)]
        for i in range(0,len(inputs),2):
            z=inputs[i:i+2]@w+b
            gs=torch.autograd.grad(z,(w,b),grad_outputs=cg['gradients'][name][i:i+2])
            for j in range(2):total[j]+=gs[j]
        error=max(float((a-c).abs().max()) for a,c in zip(full,total));assert error<1e-10
        streamed[name]=error
    result['streamed_toy_parameter_vjp_maxerrors']=streamed
    result['gradient_stack_shape']=list(cg['gradient_stack'].shape)
    result['gradient_dictionary_shares_stack_storage']=all(v.untyped_storage().data_ptr()==cg['gradient_stack'].untyped_storage().data_ptr() for v in cg['gradients'].values())
    assert result['gradient_dictionary_shares_stack_storage']
    # Omit, rather than fabricate a ratio, for a sensitivity with zero eligible mob cells.
    no_mob={**panel,'pair_mob_mask':torch.zeros_like(panel['pair_mob_mask'])}
    assert 'A1_mob' not in M.token_metric_gradients(tokens,no_mob,metric_dtype=torch.float64)['values']
    result['empty_mob_sensitivity_omitted']=True
    result['source_sha256']={str(p):M.sha256(p) for p in [Path(__file__),Path(M.__file__)]}
    out=M.DEFAULT_OUT/'metric_helper_tests.json';out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
