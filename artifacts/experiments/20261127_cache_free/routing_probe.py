"""Frozen probes for conditional routing and coarse-to-exact historical selection."""
import argparse
import json

import numpy as np
import torch
from torch.nn import functional as F

from . import granularity as G
from .cache_free import OUT, DEV


def frame_affinity(q, k, valid):
    """q [R,Q,H,E], k [R,F,N,H,E] -> mean-head frame log mass [R,Q,F]."""
    a = 0
    for h in range(q.shape[-2]):
        logits = torch.einsum('rqe,rfne->rqfn', q[:, :, h], k[:, :, :, h])
        a = a + logits.masked_fill(~valid[:, None], -1e4).logsumexp(-1) / q.shape[-2]
    return a.masked_fill(~valid.any(-1)[:, None], -torch.inf)


def conditional_choice(r, null, cand, groups):
    """Give each old candidate credit relative to the recent and already-picked evidence."""
    n = r.shape[0]
    baseline = torch.logaddexp(r[:, :, :2].logsumexp(-1), null)
    picks = torch.zeros(n, len(groups), r.shape[-1], dtype=torch.bool, device=r.device)
    for ig, group in enumerate(groups):
        local = baseline[:, group].clone()
        aff = r[:, group]
        ok = cand.clone()
        for _ in range(2):
            score = (aff - local[..., None]).sigmoid().sum(1).masked_fill(~ok, -torch.inf)
            ix = score.argmax(-1, keepdim=True)
            use = ok.gather(1, ix)
            picks[:, ig].scatter_(1, ix, picks[:, ig].gather(1, ix) | use)
            ok.scatter_(1, ix, False)
            pos = aff.gather(-1, ix[:, None].expand(-1, aff.shape[1], -1)).squeeze(-1)
            local = torch.logaddexp(local, pos.masked_fill(~use, -torch.inf))
    return picks


def shortlisted_choice(q, k, valid, cand, groups, cap, null=None):
    """Propose with compact keys and pooled block queries, then score only survivors at native resolution."""
    n, frames, ncell, nh, w = k.shape
    region = F.one_hot(G.REGION, 11).float()
    sizes = valid.float() @ region
    key = torch.einsum('rfche,rfcp->rfphe', k, valid[..., None] * region) / sizes.clamp_min(1)[..., None, None]
    if null is None:
        agg = torch.stack([q[:, g].mean(1) for g in groups], 1)
    else:
        local = frame_affinity(q, k[:, :2], valid[:, :2]).logsumexp(-1)
        # Using the native null and two recent observations is a learned cue
        # for whether a query could benefit from historical evidence.
        need = (null - local).sigmoid().clamp_min(1e-6)
        agg = torch.stack([(q[:, g]*need[:, g, None, None]).sum(1)/need[:, g].sum(1)[:, None, None] for g in groups], 1)
    approx = 0
    for h in range(nh):
        logits = torch.einsum('rge,rfpe->rgfp', agg[:, :, h], key[:, :, :, h]) + sizes.clamp_min(1).log()[:, None]
        approx = approx + logits.masked_fill((sizes == 0)[:, None], -1e4).logsumexp(-1) / nh
    proposal = approx.masked_fill(~cand[:, None], -torch.inf).topk(min(cap, frames), -1).indices
    choice = torch.zeros_like(approx, dtype=torch.bool)
    rows = torch.arange(n, device=q.device)[:, None]
    for ig, group in enumerate(groups):
        pick = proposal[:, ig]
        allowed = cand.gather(1, pick)
        if null is None:
            local = frame_affinity(q[:, group], k[rows, pick], valid[rows, pick])
            weights = local.masked_fill(~allowed[:, None], -torch.inf).softmax(-1).nan_to_num(0)
            score = weights.sum(1).masked_fill(~allowed, -torch.inf)
            ix = score.topk(min(2, pick.shape[-1]), -1).indices
            choice[:, ig].scatter_(1, pick.gather(1, ix), allowed.gather(1, ix))
        else:
            keep=torch.cat([torch.arange(2,device=q.device)[None].expand(n,-1),pick],1)
            eligible=F.pad(allowed,(2,0))
            exact=frame_affinity(q[:, group],k[rows,keep],valid[rows,keep])
            selected=conditional_choice(exact,null[:,group],eligible,[torch.arange(len(group),device=q.device)])[:,0,2:]
            choice[:,ig].scatter_(1,pick,selected)
    return choice


def narrow_old_payload(q, keys, v, null_key, picks, groups, n_keep):
    """A bounded old-payload probe. Keep native high-attention tokens within each chosen donor."""
    rows=torch.arange(len(q),device=q.device)[:,None]
    recent=torch.arange(2,device=q.device)[None].expand(len(q),-1)
    keep=torch.zeros(len(q),q.shape[1],keys.shape[1],keys.shape[2],device=q.device,dtype=torch.bool)
    keep[:,:,:2]=v[:,None,:2]
    for ig,g in enumerate(groups):
        has, old=picks[:,ig].long().topk(2,-1)
        chosen=torch.cat([recent,old],1)
        ok=v[rows,chosen].clone()
        ok[:,2:] &= has[...,None].bool()
        k=keys[rows,chosen]
        p=0
        for h in range(q.shape[-2]):
            qt=q[:,g,h]
            logits=torch.einsum('rqe,rfke->rqfk',qt,k[:,:,:,h]).masked_fill(~ok[:,None],-1e4)
            n=qt[...,:null_key.shape[-1]] @ null_key[h].float()
            mass=torch.cat([logits.flatten(-2),n[...,None]],-1).softmax(-1)[...,:-1].unflatten(-1,(4,-1))
            p=p+mass[:,:,2:] / q.shape[-2]
        cap=len(g) if n_keep=='area' else (max(8,len(g)) if n_keep=='floor8' else n_keep)
        token_id=p.amax(1).topk(min(cap,keys.shape[2]),-1).indices
        local=torch.zeros_like(ok[:,2:]).scatter_(-1,token_id,True)&ok[:,2:]
        old_keep=torch.zeros(len(q),keys.shape[1],keys.shape[2],device=q.device,dtype=torch.bool)
        old_keep.scatter_(1,old[...,None].expand_as(local),local)
        # Dummy padded picks can point at a recent frame, so merge rather than
        # overwriting the two recent donors.
        keep[:,g] |= old_keep[:,None]
    return keep


def make_router(variant, member, stash, cap, tokens):
    groups = [torch.nonzero(g).flatten() for g in member]

    @torch.no_grad()
    def route(Q, K, valid, null_key):
        b,t,k,n = valid.shape
        nq,nh,w = Q.shape[-3:]
        with torch.autocast(device_type=Q.device.type,enabled=False):
            q=Q.flatten(0,1).float(); keys=K.flatten(0,1).float(); v=valid.flatten(0,1)
            present=v.any(-1)
            cand=present.clone();cand[:,:2]=False
            if variant in ('conditional','shared_conditional','conditional_shortlist','conditional_patch'):
                null=torch.einsum('rqhe,he->rq',q[...,:null_key.shape[-1]],null_key.float())/nh
                if variant in ('conditional','shared_conditional'):
                    r=frame_affinity(q,keys,v)
                    picks=conditional_choice(r,null,cand,groups)
                else:
                    picks=shortlisted_choice(q,keys,v,cand,groups,cap,null)
            elif variant=='bias_vote':
                r=frame_affinity(q,keys,v)
                votes=r.masked_fill(~cand[:,None],-torch.inf).softmax(-1).nan_to_num(0)
                scores=torch.einsum('gq,rqf->rgf',member.float(),votes).masked_fill(~cand[:,None],-torch.inf)
                ids=scores.topk(2,-1).indices
                picks=torch.zeros_like(scores,dtype=torch.bool).scatter_(-1,ids,True)&cand[:,None]
            else:
                picks=shortlisted_choice(q[...,:-1],keys[...,:-1],v,cand,groups,cap)
            allow=torch.einsum('gq,rgf->rqf',member.float(),picks.float())>0
            allow[...,:2]=present[:,None,:2]
            stash['chosen']=picks.reshape(b,t,len(groups),k)
            stash['allow']=allow.reshape(b,t,nq,k)
            if variant=='conditional_patch':
                old=narrow_old_payload(q,keys,v,null_key,picks,groups,tokens)
                return stash['allow'],old.reshape(b,t,nq,k,n)
        return stash['allow']
    route.with_read_logits=True
    return route


def run(variant,cap,tokens):
    suffix=str(cap) if variant.endswith('shortlist') else (str(tokens) if variant=='conditional_patch' else '')
    G.TAG='_'+variant+suffix
    original=G.router
    G.router=lambda mode,member,stash:make_router(variant,member,stash,cap,tokens)
    try:
        G.main('frame' if variant=='shared_conditional' else 'block')
    finally:
        G.router=original


def report():
    names={'rule':'gran_entering','exact_block':'gran_block','region':'gran_block_region',
           'conditional':'gran_block_conditional','shortlist8':'gran_block_shortlist8','shortlist12':'gran_block_shortlist12',
           'conditional_shortlist8':'gran_block_conditional_shortlist8','conditional_shortlist12':'gran_block_conditional_shortlist12',
           'bias_vote':'gran_block_bias_vote','shared_conditional':'gran_frame_shared_conditional',
           'conditional_patch8':'gran_block_conditional_patch8'}
    rows={name: (np.load(OUT/f'{file}.npz'),np.load(OUT/f'{file}_diag.npz')) for name,file in names.items() if (OUT/f'{file}_diag.npz').exists()}
    ref,diag=rows['rule']; ok=diag['poolable'].astype(bool)
    eps,ix=np.unique(ref['ep'][ok],return_inverse=True)
    idx=np.random.default_rng(281101).integers(len(eps),size=(2000,len(eps)))
    out={'requests':int(ok.sum()),'episodes':len(eps),'arms':{}}
    for name,(row,d) in rows.items():
        assert np.array_equal(row['ep'],ref['ep']) and np.array_equal(row['time'],ref['time']) and np.array_equal(d['poolable'].astype(bool),ok)
        losses={}
        for k in ('full','s0_full','previous_moved','archived_return','lighting'):
            r=ref['intact/'+k][ok];a=row['intact/'+k][ok]
            b=np.bincount(ix,weights=r);diff=np.bincount(ix,weights=a-r)
            vals=100*diff[idx].sum(1)/b[idx].sum(1).clip(1e-12)
            losses[k]=[100*float(diff.sum()/b.sum()),*np.quantile(vals,(.025,.975)).tolist()]
        out['arms'][name]={'loss_vs_rule':losses,'coverage_by_signal':{str(l):float(d[f'L{l}_archived_covered'][ok].sum()/d[f'L{l}_archived'][ok].sum()) for l in G.A.PA.LEVELS},
                           'routed_union_mean':float(d['L0_distinct_frames'][ok].mean())}
    (OUT/'routing_probe_summary.json').write_text(json.dumps(out,indent=2)+'\n')
    for label,arm in out['arms'].items():
        print(label,arm,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['conditional','shared_conditional','shortlist','conditional_shortlist','conditional_patch','bias_vote','report']);p.add_argument('--cap',type=int,default=8)
    p.add_argument('--tokens',type=int,default=8)
    a=p.parse_args()
    if a.mode=='report':
        report()
    else:
        run(a.mode,a.cap,a.tokens)
