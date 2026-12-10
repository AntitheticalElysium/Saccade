"""Memory-bounded legacy Part-B metric cotangents on frozen token caches.

No ViT/world call is made here. `token_metric_gradients` accepts native ViT patch
tokens BEFORE spatial_eval's extra per-token LayerNorm. Its cotangents are with
respect to exactly those native tokens. A caller can stream an eval-mode ViT in
microbatches and sum vector-Jacobian products, without an all-frame ViT graph.

Replication choices are explicit: A1 is a GLOBAL energy ratio; A3 controls tile
and zombie/cow bits only and INCLUDES player cell31; its TSS is global. The mob
ridge is fitted only on the original Part-B FIT static frames and then frozen.
Separately named, predeclared sensitivities use all16mob-layer combinations
without player31 for A3, and persistent nonzero full mob layers for A1_mob.
They never replace the legacy primary metrics.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DIAG = ROOT/'artifacts/eda/diagnosis_futures_v1'
DEFAULT_SPLIT = ROOT/'artifacts/eda/spatial_encoder_v1/split_v2.json'
DEFAULT_OUT = ROOT/'artifacts/eda/backbone_mechanism_v2'
LEGACY = ROOT/'artifacts/experiments/20261016_spatial_encoder/backbone_mechanism.py'
LAYOUT_SOURCE = ROOT/'artifacts/experiments/20261015_whiteboard/objective_audit.py'
SHIFTS = ((0,0),(-1,0),(1,0),(0,-1),(0,1))


def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()


def tensor_sha256(x):
    return hashlib.sha256(x.contiguous().numpy().tobytes()).hexdigest()


def _layout(vis):
    """Exact objective_audit.layout decoding, including full layer for A1 masks."""
    v=vis.float()
    tile=v[...,:1071].reshape(*v.shape[:-1],63,17).argmax(-1)
    mob=v[...,1071:1512].reshape(*v.shape[:-1],63,7)>0
    layer=mob[...,0].long()+2*mob[...,1].long()+4*mob[...,2].long()+8*mob[...,3:].any(-1).long()
    return tile,layer


def _shift_of(t0,t1):
    """Exact legacy five-shift tile match; ties favor the earlier/zero shift."""
    a,b=t0.view(7,9),t1.view(7,9)
    best,arg=None,(0,0)
    for dr,dc in SHIFTS:
        rs=slice(max(0,-dr),7-max(0,dr));cs=slice(max(0,-dc),9-max(0,dc))
        rt=slice(max(0,dr),7+min(0,dr));ct=slice(max(0,dc),9+min(0,dc))
        e=float((b[rs,cs]!=a[rt,ct]).float().mean())
        if best is None or e<best:best,arg=e,(dr,dc)
    return arg


def _sources(dr,dc):
    src=torch.full((63,),-1,dtype=torch.long)
    for r in range(7):
        for c in range(9):
            rr,cc=r+dr,c+dc
            if 0<=rr<7 and 0<=cc<9:src[r*9+c]=rr*9+cc
    return src


def build_legacy_panel(diag=DEFAULT_DIAG,split_path=DEFAULT_SPLIT,n_pairs=256,n_frames=512):
    """Replicate legacy `_panel`, retaining its actual counts/order and pixel IDs.

    Read source payloads with mmap+CPU. Only selected images/labels are copied.
    The old seed argument was unused; selection is sorted-file/row traversal.
    Duplicate pixels in pair/static slots remain separate, as in old `_metrics`.
    """
    diag,split_path=Path(diag),Path(split_path)
    split=json.loads(split_path.read_text());fit=set(split['fit'])
    pair_frames=[];static_frames=[];pair_src=[];pair_mask=[];pair_mob_mask=[]
    pair_ids=[];static_ids=[];static_tile=[];static_layer=[];labels=[]
    shards=[];dead_roots=[];ri=0
    for file in sorted(diag.glob('seed-*.pt')):
        rows=torch.load(file,map_location='cpu',mmap=True,weights_only=False)
        used=False
        for local,r in enumerate(rows):
            if ri in fit:
                if bool(r['future_dead'][0][0]):dead_roots.append(ri)
                else:
                    fr=torch.cat([r['context'][-1:],r['future_frames'][0][0:1]])
                    vis=torch.cat([r['root_visible'][None],r['future_visible'][0][0:1]])
                    tile,layer=_layout(vis)
                    dr,dc=_shift_of(tile[0],tile[1]);src=_sources(dr,dc);s=src.clamp_min(0)
                    pers=(src>=0)&(tile[1]==tile[0][s])&(layer[1]==layer[0][s])&(torch.arange(63)!=31)&(s!=31)
                    ident=dict(root_index=ri,file=str(file),local_row=local,episode_seed=int(r['seed']),
                               root_step=int(r['step']),future_index=0,future_step=1)
                    if (dr,dc)!=(0,0) and bool(pers.any()) and len(pair_frames)<n_pairs:
                        pair_frames.append(fr.clone());pair_src.append(s);pair_mask.append(pers)
                        pair_mob_mask.append(pers & (layer[1]!=0))
                        pair_ids.append({**ident,'shift':[dr,dc]});used=True
                    if len(static_frames)<n_frames:
                        static_frames.append(fr[0].clone());static_tile.append(tile[0]);static_layer.append(layer[0])
                        labels.append(torch.stack([(layer[0]&1)>0,(layer[0]&2)>0],-1))
                        static_ids.append(ident);used=True
            ri+=1
        if used:
            st=file.stat();shards.append(dict(path=str(file),bytes=st.st_size,mtime_ns=st.st_mtime_ns))
        del rows
    if not pair_frames or not static_frames:raise ValueError('legacy panel has no moved pairs or static frames')
    pairs=torch.stack(pair_frames);frames=torch.stack(static_frames)
    tile=torch.stack(static_tile);layer=torch.stack(static_layer)
    g1=(tile*4+(layer&3)).long();g2=g1*63+torch.arange(63)[None]
    gf=(tile*16+(layer&15)).long();gfp=gf*63+torch.arange(63)[None]
    nonplayer=torch.arange(63)!=31
    p,n=len(pairs),len(frames)
    images=torch.cat([pairs.flatten(0,1),frames])
    panel=dict(format='legacy_part_b_metric_panel_v2',frames=images,images=images,
               pair_indices=torch.arange(2*p).view(p,2),static_indices=torch.arange(2*p,2*p+n),
               pair_sources=torch.stack(pair_src),pair_mask=torch.stack(pair_mask),pair_mob_mask=torch.stack(pair_mob_mask),
               static_labels=torch.stack(labels),static_tiles=tile,static_full_layer=layer,
               content_groups=g1,position_groups=g2,
               content_counts=torch.bincount(g1.flatten(),minlength=68),
               position_counts=torch.bincount(g2.flatten(),minlength=68*63),
               full_content_groups=gf,full_position_groups=gfp,nonplayer_mask=nonplayer,
               full_content_counts=torch.bincount(gf[:,nonplayer].flatten(),minlength=17*16),
               full_position_counts=torch.bincount(gfp[:,nonplayer].flatten(),minlength=17*16*63),
               pair_ids=pair_ids,static_ids=static_ids,
               metadata=dict(requested_pairs=n_pairs,requested_static_frames=n_frames,
                             actual_pairs=p,actual_static_frames=n,all_token_frame_slots=len(images),
                             registered_fit_roots=len(fit),registered_fit_root_ids=split['fit'],
                             fit_roots_dead_at_factual_step1=dead_roots,
                             pair_episodes=len({x['episode_seed'] for x in pair_ids}),
                             static_episodes=len({x['episode_seed'] for x in static_ids}),
                             persisting_moved_cells=int(torch.stack(pair_mask).sum()),
                             persisting_moved_mob_cells=int(torch.stack(pair_mob_mask).sum()),
                             moved_pairs_with_persisting_mobs=int(torch.stack(pair_mob_mask).any(1).sum()),
                             moved_mob_pair_episodes=len({p['episode_seed'] for p,m in zip(pair_ids,pair_mob_mask) if bool(m.any())}),
                             static_map_cells=n*63,static_zombie_cells=int(torch.stack(labels)[:,:,0].sum()),
                             static_cow_cells=int(torch.stack(labels)[:,:,1].sum()),
                             unused_legacy_seed=20261112,
                             a3='tile*4+(full_mob_layer&3); all63mapcells including player31',
                             a1='full mob layer matched; source/destination player31 excluded',
                             sensitivities={'A1_mob':'same global A1 ratio restricted to persistent full_mob_layer!=0; omit when denominator zero',
                                            'A3_full_nonplayer':'tile*16+(full_mob_layer&15);excludeplayer31;own global TSS'},
                             frame_layout='pair0context,pair0future,...,then every static root context in traversal order',
                             source_shards_metadata_only=shards,
                             source_sha256={str(x):sha256(x) for x in [split_path,LEGACY,LAYOUT_SOURCE,Path(__file__)]}))
    panel['metadata']['selected_tensor_sha256']={k:tensor_sha256(panel[k]) for k in
                                                ['frames','pair_sources','pair_mask','pair_mob_mask','static_labels','content_groups','full_content_groups']}
    return panel


def save_legacy_panel(path=DEFAULT_OUT/'panel.pt',**kwargs):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    p=build_legacy_panel(**kwargs)
    if path.exists():
        old=torch.load(path,map_location='cpu',mmap=True,weights_only=False)
        if old['metadata']!=p['metadata']:raise ValueError('existing frozen metric panel differs; refusing replacement')
        return old
    torch.save(p,path)
    (path.parent/'panel_metadata.json').write_text(json.dumps(p['metadata'],indent=2)+'\n')
    return p


@torch.no_grad()
def fit_frozen_ridge(x,y,lam=1e-2):
    """Legacy FIT-only detached ridge, including a regularized intercept."""
    xd=torch.cat([x.detach().double(),torch.ones(len(x),1,device=x.device,dtype=torch.float64)],1)
    a=xd.T@xd
    a=a+lam*torch.trace(a)/len(a)*torch.eye(len(a),device=x.device,dtype=torch.float64)
    return torch.linalg.solve(a,xd.T@y.detach().double()).to(x.dtype)


def metrics_from_tokens(raw_tokens,panel,W=None,*,device=None,metric_dtype=torch.float32):
    """Return differentiable global scalars, detached ridge W, and scalar parts.

    raw_tokens[nslots,patches>=63,D] are BEFORE the extra LayerNorm. Device is
    explicit/derived from input, never hard-coded CUDA. `metric_dtype=float32`
    matches the legacy metric; float64 is supported for numerical verification.
    W, if supplied, is always detached. Its fitting derivative is never taken.
    """
    device=raw_tokens.device if device is None else torch.device(device)
    z=F.layer_norm(raw_tokens.to(device=device,dtype=metric_dtype),(raw_tokens.shape[-1],))[:,:63]
    pi=panel['pair_indices'].to(device);si=panel['static_indices'].to(device)
    if z.ndim!=3 or len(z)!=2*len(pi)+len(si):raise ValueError('token slot count/shape does not match frozen panel')
    source=panel['pair_sources'].to(device);mask=panel['pair_mask'].to(device)
    z0,z1=z[pi[:,0]],z[pi[:,1]]
    aligned=z0.gather(1,source[:,:,None].expand(-1,-1,z.shape[-1]))
    num=(z1[mask]-aligned[mask]).square().sum()
    den=(z1[mask]-z0[mask]).square().sum()
    if not bool(den.detach()>0):raise ValueError('A1 screen-copy denominator is zero')
    a1=num/den
    x=z[si].reshape(-1,z.shape[-1])
    g1=panel['content_groups'].to(device).reshape(-1)
    g2=panel['position_groups'].to(device).reshape(-1)
    def square_group_means(xx,g,count,G):
        n=(panel[count].to(device=device,dtype=x.dtype) if count in panel else
           torch.bincount(g,minlength=G).to(xx.dtype))
        sums=torch.zeros(G,xx.shape[-1],device=device,dtype=xx.dtype).index_add(0,g,xx)
        return (sums.square().sum(-1)/n.clamp_min(1)).sum()
    coarse=square_group_means(x,g1,'content_counts',68)
    fine=square_group_means(x,g2,'position_counts',68*63)
    tss=x.square().sum()-x.sum(0).square().sum()/len(x)
    if not bool(tss.detach()>0):raise ValueError('A3 global TSS is zero')
    a3=(fine-coarse)/tss
    y=panel['static_labels'].to(device=device,dtype=x.dtype).reshape(-1,2)
    if W is None:W=fit_frozen_ridge(x,y)
    W=W.detach().to(device=device,dtype=x.dtype)
    if W.shape!=(x.shape[1]+1,2):raise ValueError('frozen ridge shape mismatch')
    probe=(torch.cat([x,torch.ones(len(x),1,device=device,dtype=x.dtype)],1)@W-y).square().mean()
    metrics={'A1':a1,'A3':a3,'probe':probe}
    parts=dict(A1_numerator=num,A1_denominator=den,A3_numerator=fine-coarse,A3_TSS=tss,
               A3_content_group_mean_square=coarse,A3_position_group_mean_square=fine)
    if 'pair_mob_mask' in panel:
        mm=panel['pair_mob_mask'].to(device)
        mn=(z1[mm]-aligned[mm]).square().sum();md=(z1[mm]-z0[mm]).square().sum()
        parts.update(A1_mob_numerator=mn,A1_mob_denominator=md,A1_mob_cells=mm.sum())
        if bool(md.detach()>0):metrics['A1_mob']=mn/md
    if 'full_content_groups' in panel:
        nonplayer=panel['nonplayer_mask'].to(device)
        xf=z[si][:,nonplayer].reshape(-1,z.shape[-1])
        cf=panel['full_content_groups'].to(device)[:,nonplayer].reshape(-1)
        pf=panel['full_position_groups'].to(device)[:,nonplayer].reshape(-1)
        cs=square_group_means(xf,cf,'full_content_counts',17*16)
        ps=square_group_means(xf,pf,'full_position_counts',17*16*63)
        tf=xf.square().sum()-xf.sum(0).square().sum()/len(xf)
        parts.update(A3_full_nonplayer_numerator=ps-cs,A3_full_nonplayer_TSS=tf)
        if bool(tf.detach()>0):metrics['A3_full_nonplayer']=(ps-cs)/tf
    return metrics,W,parts


def token_metric_gradients(raw_tokens,panel,W=None,*,device='cpu',metric_dtype=torch.float32,
                           names=None,gradients_to_cpu=True):
    """Fit ridge once, freeze it, and return leaf cotangents for streamed VJPs.

    Cotangents already contain the derivative of the extra per-token LN. Stream
    native backbone tokens, NOT doubly-normalized tokens, into the matching VJP.
    The caller must hold encoder eval mode and unchanged parameters/buffers.
    Repeated image slots are intentionally retained and their VJPs add normally.
    """
    leaf=raw_tokens.detach().to(device=device,dtype=metric_dtype).clone().requires_grad_(True)
    metrics,W,parts=metrics_from_tokens(leaf,panel,W,device=device,metric_dtype=metric_dtype)
    names=tuple(metrics) if names is None else tuple(names)
    gradient_stack=torch.empty((len(names),*leaf.shape),device='cpu' if gradients_to_cpu else leaf.device,dtype=leaf.dtype)
    for j,name in enumerate(names):
        g=torch.autograd.grad(metrics[name],leaf,retain_graph=j<len(names)-1)[0].detach()
        gradient_stack[j].copy_(g)
    gradients={name:gradient_stack[j] for j,name in enumerate(names)}
    return dict(values={k:float(v.detach()) for k,v in metrics.items()},
                gradients=gradients,gradient_names=list(names),gradient_stack=gradient_stack,ridge=W.detach().cpu(),
                parts={k:float(v.detach()) for k,v in parts.items()},
                normalization='native backbone tokens -> extra per-token F.layer_norm -> first63mapcells',
                ridge_fit_scope='original FIT static root-context frames only; coefficients detached',
                gradient_boundary='native backbone token cache before extra LayerNorm',
                device=str(device),metric_dtype=str(metric_dtype))


def metric_value_gradient(raw_tokens,panel,name,W=None,**kwargs):
    """Convenience API returning (scalar value, token cotangent, frozen W)."""
    result=token_metric_gradients(raw_tokens,panel,W,names=(name,),**kwargs)
    return result['values'][name],result['gradients'][name],result['ridge']


def main():
    p=argparse.ArgumentParser();p.add_argument('--build-panel',action='store_true')
    p.add_argument('--out',type=Path,default=DEFAULT_OUT/'panel.pt');a=p.parse_args()
    torch.set_num_threads(2)
    if not a.build_panel:p.error('this helper CLI only builds the frozen panel; no model call or fitting')
    result=save_legacy_panel(a.out)
    print(json.dumps({k:v for k,v in result['metadata'].items() if k not in
                      ('registered_fit_root_ids','source_shards_metadata_only')},indent=2))


if __name__=='__main__':main()
