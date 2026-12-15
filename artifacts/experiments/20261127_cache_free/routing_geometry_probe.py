"""Frozen tests of shortlist size, physical token reach, and overlapping query windows."""
import argparse
import json

import numpy as np
import torch
from torch.nn import functional as F

from . import cache_free as C
from . import granularity as G
from . import routing_probe as P

CASES=('payload4','payload8','payload_area','payload16','halo1','mapwide','short4','inherited8','entering8',
       'stress4','stress8','stress_area','stress_full','fused_exact')


def with_halo(groups, member):
    world=torch.cat(groups[:9])
    coords=torch.stack([world//C.M.GRID,world%C.M.GRID],-1)
    expanded=[]
    for g in groups[:9]:
        gc=torch.stack([g//C.M.GRID,g%C.M.GRID],-1)
        close=(coords[:,None]-gc[None]).abs().amax(-1).amin(-1)<=1
        expanded.append(world[close])
    return expanded+groups[9:]


def rerank(q, keys, valid, null, cand, shared, groups):
    n,frames=keys.shape[:2]
    ids=shared[:,None].expand(-1,len(groups),-1)
    picked=torch.zeros(n,len(groups),frames,device=q.device,dtype=torch.bool)
    rr=torch.arange(n,device=q.device)[:,None]
    recent=torch.arange(2,device=q.device)[None].expand(n,-1)
    for ig,g in enumerate(groups):
        shortlist=ids[:,ig]
        take=torch.cat([recent,shortlist],-1)
        allowed=F.pad(cand.gather(1,shortlist),(2,0))
        lof=P.frame_affinity(q[:,g],keys[rr,take],valid[rr,take])
        sub=P.conditional_choice(lof,null[:,g],allowed,[torch.arange(len(g),device=q.device)])[:,0,2:]
        picked[:,ig].scatter_(1,shortlist,sub)
    return picked


def make_route(case, member, stash):
    owner=[torch.nonzero(g).flatten() for g in member]
    voters=with_halo(owner,member) if case=='halo1' else owner
    n_keep={'payload4':4,'payload_area':'area','payload16':16,'stress4':4,'stress_area':'area'}.get(case,8)
    if case=='fused_exact':
        from .fused_frame_scorer import fused, choose_fused
        table=torch.full((len(owner),max(map(len,owner))),-1,device=member.device,dtype=torch.int32)
        for i,g in enumerate(owner): table[i,:len(g)]=g

    @torch.no_grad()
    def route(Q,K,valid,nk,score):
        b,t,k,n=valid.shape
        fixture=C.OUT/'frame_scorer_fixture.pt'
        if case!='mapwide' and k>=320 and not fixture.exists():
            # Use a few long real requests rather than fabricate score geometry.
            best=valid.flatten(0,1).any(-1).sum(-1).topk(min(4,b*t)).indices
            qs=Q.flatten(0,1).index_select(0,best).cpu().contiguous()
            ks=K.flatten(0,1).index_select(0,best).cpu().contiguous()
            vs=valid.flatten(0,1).index_select(0,best).cpu().contiguous()
            torch.save({'q':qs,'k':ks,'valid':vs,'null_key':nk.detach().cpu(),'member':member.cpu(),
                        'regions':G.REGION.cpu()},fixture)
        q=Q.flatten(0,1).float()
        keys=K.flatten(0,1).float()
        v=valid.flatten(0,1)
        if case.startswith('stress'):
            v=v.clone();v[:,:2]=False
            stash['stress']=True
        with torch.autocast(device_type=q.device.type,enabled=False):
            present=v.any(-1)
            cand=present.clone();cand[:,:2]=False
            null=torch.einsum('rqhe,he->rq',q[...,:nk.shape[-1]],nk.float())/q.shape[-2]
            if case=='fused_exact':
                raw=fused(Q.flatten(0,1).to(torch.bfloat16).contiguous(),K.flatten(0,1).to(torch.bfloat16).contiguous(),v.contiguous())
                ids=choose_fused(raw,null,present,table)
                picks=torch.zeros(len(q),len(owner),k,device=q.device,dtype=torch.bool).scatter_(-1,ids.long().clamp_min(0),True)
                picks[:,:,:2]=False
            elif case=='mapwide':
                picks=P.conditional_choice(P.frame_affinity(q,keys,v),null,cand,voters)
            elif case in ('inherited8','entering8'):
                rank=score.flatten(0,1).float() if case=='inherited8' else -torch.arange(k,device=q.device,dtype=torch.float32)[None].expand(len(q),-1)
                short=rank.masked_fill(~cand,-torch.inf).topk(min(8,k-2),-1).indices
                picks=rerank(q,keys,v,null,cand,short,voters)
            else:
                cap=4 if case=='short4' else 8
                picks=P.shortlisted_choice(q,keys,v,cand,voters,cap,null)
            allow=torch.einsum('gq,rgf->rqf',member.float(),picks.float())>0
            allow[...,:2]=present[:,None,:2]
            stash['chosen']=picks.reshape(b,t,len(owner),k)
            stash['allow']=allow.reshape(b,t,q.shape[1],k)
            if case in ('mapwide','fused_exact'):
                return stash['allow']
            token_keep=(allow[...,None]&v[:,None] if case=='stress_full'
                        else P.narrow_old_payload(q,keys,v,nk,picks,owner,n_keep))
            stash['token_keep']=token_keep
            return stash['allow'],token_keep.reshape(b,t,q.shape[1],k,n)
    route.with_frame_score=True
    return route


def run(case):
    G.TAG='_geom_'+case
    original,groups=G.router,G.groups
    G.router=lambda mode,member,stash:make_route(case,member,stash)
    def occupied(mode,parts):
        member=groups(mode,parts)
        return member[member.any(1)] if mode=='map' else member
    G.groups=occupied
    try:
        G.main('map' if case=='mapwide' else 'block')
    finally:
        G.router,G.groups=original,groups


def report():
    names={'rule':'gran_entering','exact_block':'gran_block_conditional',
           'patch8_prior':'gran_block_conditional_patch8',
           **{case:f'gran_{"map" if case=="mapwide" else "block"}_geom_{case}' for case in CASES}}
    data={name:(np.load(C.OUT/f'{stem}.npz'),np.load(C.OUT/f'{stem}_diag.npz')) for name,stem in names.items()
          if (C.OUT/f'{stem}_diag.npz').exists()}
    ref,diag=data['rule'];take=diag['poolable'].astype(bool)
    ep,cluster=np.unique(ref['ep'][take],return_inverse=True)
    draw=np.random.default_rng(281109).integers(len(ep),size=(2000,len(ep)))
    result={'requests':int(take.sum()),'episodes':len(ep),'arms':{}}
    for name,(row,d) in data.items():
        assert all(np.array_equal(row[x],ref[x]) for x in ('ep','time')) and np.array_equal(d['poolable'],take),name
        res={}
        for key in ('full','s0_full','previous_moved','archived_return','new','hud','glimpse','lighting'):
            b=ref['intact/'+key][take]
            a=row['intact/'+key][take]
            z=np.bincount(cluster,weights=a-b);v=np.bincount(cluster,weights=b)
            p=100*z[draw].sum(1)/v[draw].sum(1)
            res[key]=[100*float(z.sum()/v.sum()),*np.quantile(p,(.025,.975)).tolist()]
        frame,token,payload,stress={}, {}, {}, {}
        for l in G.A.PA.LEVELS:
            k=f'L{l}_';n=d[k+'archived'][take].sum()
            frame[l]=float(d[k+'archived_covered'][take].sum()/n)
            if k+'archived_token_covered' in d:
                token[l]=float(d[k+'archived_token_covered'][take].sum()/n)
                payload[l]=float(d[k+'old_tokens_per_query'][take].mean())
            if k+'stress_eligible' in d:
                eligible=d[k+'stress_eligible'][take].sum()
                stress[l]={'eligible_cells':int(eligible),'frame_reach':float(d[k+'stress_frame_covered'][take].sum()/eligible),
                           'token_reach':float(d[k+'stress_token_covered'][take].sum()/eligible)}
        result['arms'][name]={'loss_vs_rule':res,'frame_reach':frame,'token_reach':token,
                              'historical_tokens_per_query':payload,'stress':stress,'mean_union':float(d['L0_distinct_frames'][take].mean())}
    result['paired']={}
    for a,b in [('halo1','payload8'),('mapwide','exact_block'),('payload4','payload8'),('payload_area','payload8'),
                ('payload16','payload8'),('short4','payload8'),('stress4','stress_full'),('stress8','stress_full'),
                ('stress_area','stress_full')]:
        if a not in data or b not in data:
            continue
        out={}
        for key in ('full','s0_full','archived_return','lighting','hud'):
            x,y=(data[z][0]['intact/'+key][take] for z in (a,b))
            d=np.bincount(cluster,weights=x-y);n=np.bincount(cluster,weights=y)
            p=100*d[draw].sum(1)/n[draw].sum(1)
            out[key]=[100*float(d.sum()/n.sum()),*np.quantile(p,(.025,.975)).tolist()]
        result['paired'][f'{a} vs {b}']=out
    (C.OUT/'routing_geometry_summary.json').write_text(json.dumps(result,indent=2)+'\n')
    for name,row in result['arms'].items():
        print(name,{k:round(v[0],3) for k,v in row['loss_vs_rule'].items()},row['frame_reach'],row['token_reach'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('case',choices=[*CASES,'report']);a=p.parse_args()
    report() if a.case=='report' else run(a.case)
