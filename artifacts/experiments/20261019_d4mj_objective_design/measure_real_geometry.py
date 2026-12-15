"""Forward-only real Raw fork geometry; no fitting or synthetic examples."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['OMP_NUM_THREADS']='2'
os.environ['OPENBLAS_NUM_THREADS']='1'
import hashlib,json,time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
CATS=('persist','entering','mob_change','tile_change','player','hud_frame_any_changed','hud_frame_unchanged')

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for x in iter(lambda:f.read(8<<20),b''):h.update(x)
    return h.hexdigest()
def write(p,x):Path(p).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def layout(vis):
    v=vis.float();tiles=v[...,:1071].reshape(*v.shape[:-1],63,17).argmax(-1)
    mob=v[...,1071:1512].reshape(*v.shape[:-1],63,7)>0
    lay=mob[...,0].long()+2*mob[...,1].long()+4*mob[...,2].long()+8*mob[...,3:].any(-1).long()
    return tiles,lay,(torch.cat([v[...,1512:1516],v[...,1522:1534]],-1)*9).round()
def source(t0,t1):
    a=t0.view(7,9);b=t1.view(7,9);candidates=[]
    for dr,dc in ((0,0),(-1,0),(1,0),(0,-1),(0,1)):
        rs=slice(max(0,-dr),7-max(0,dr));cs=slice(max(0,-dc),9-max(0,dc))
        rt=slice(max(0,dr),7+min(0,dr));ct=slice(max(0,dc),9+min(0,dc))
        candidates.append((float((b[rs,cs]!=a[rt,ct]).float().mean()),dr,dc))
    _,dr,dc=min(candidates,key=lambda x:x[0]);src=torch.full((81,),-1,dtype=torch.long);src[63:]=torch.arange(63,81)
    for r in range(7):
        for c in range(9):
            if 0<=r+dr<7 and 0<=c+dc<9:src[r*9+c]=(r+dr)*9+c+dc
    return src

def run():
    torch.set_num_threads(2);started=time.time()
    if not (HERE/'raw_forks.pt').exists():
        rows=[]
        for p in sorted((ROOT/'artifacts/eda/diagnosis_futures_v1').glob('seed-*.pt')):
            rows.extend((p,i,r) for i,r in enumerate(torch.load(p,map_location='cpu',weights_only=False,mmap=True)))
        ids=torch.randperm(len(rows),generator=torch.Generator().manual_seed(20261060))[:240].tolist()
        seen=set();selected=[]
        for i in ids:
            if rows[i][2]['seed'] in seen:continue
            seen.add(rows[i][2]['seed']);selected.append(rows[i])
            if len(selected)==32:break
        assert len(selected)==32
        from d4mj.lewm import LeWMEncoder
        from d4mj.config import load_recipe
        ckpath=ROOT/'artifacts/lewm_m4_canonical/raw/joint/step-010000.pt'
        ck=torch.load(ckpath,map_location='cpu',weights_only=False,mmap=True)
        enc=LeWMEncoder(load_recipe(ROOT/'d4mj/recipes/lewm_mamba_raw.json')).freeze()
        enc.load_state_dict(ck['modules']['encoder']);cached=[];meta=[]
        with torch.inference_mode():
            for order,(p,i,r) in enumerate(selected):
                frames=torch.cat([r['context'][-1:],r['onestep_frames'].flatten(0,1)])
                z=[]
                for j in range(0,len(frames),64):z.append(F.layer_norm(enc._hidden(frames[j:j+64,None])[2].float(),(192,)).half())
                z=torch.cat(z);cached.append(dict(root=z[0],next=z[1:].reshape(4,17,81,192),root_visible=r['root_visible'],visible=r['onestep_visible'],dead=r['onestep_dead']))
                meta.append(dict(file=str(p.relative_to(ROOT)),index=i,seed=r['seed'],step=r['step'],file_sha256=sha(p)))
                if (order+1)%8==0:print(json.dumps(dict(encoded_roots=order+1,seconds=time.time()-started)),flush=True)
        torch.save(cached,HERE/'raw_forks.pt')
        write(HERE/'frames_manifest.json',dict(roots=32,episodes=32,selected=meta,checkpoint_sha256=sha(ckpath),
            stage='Raw final backbone + extra affine-free LN + FP16 rounding; CPU FP32 encoder',
            source_sha256=sha(__file__),plan_sha256=sha(HERE/'MEASUREMENT_PLAN.md')))
    data=torch.load(HERE/'raw_forks.pt',map_location='cpu',weights_only=False,mmap=True)
    trainpath=ROOT/'artifacts/eda/mechanistic_spatial_audit_v1/native_features.pt'
    train=torch.load(trainpath,map_location='cpu',weights_only=False,mmap=True)['train']['raw'].float()
    g=torch.Generator().manual_seed(2026101907)
    i=torch.randint(len(train),(2048,),generator=g);j=(i+torch.randint(1,len(train),(2048,),generator=g))%len(train)
    pos=torch.randint(81,(2048,),generator=g)
    bandwidth=float((train[i,0,pos]-train[j,0,pos]).norm(dim=-1).median())
    weights=torch.randn(3,192,64,generator=g)/torch.tensor([bandwidth/8,bandwidth/2,2*bandwidth])[:,None,None]
    phase=2*torch.pi*torch.rand(3,64,generator=g)
    def phi(x):return (torch.cos(torch.einsum('...d,sdk->...sk',x,weights)+phase)*((2/(64*3))**.5)).flatten(-2)
    result={n:{m:np.zeros(7,dtype=float) for m in ('copy_change','action_center_energy')} for n in ('raw','kernel')}
    cross={n:[] for n in result};cellcounts=np.zeros(7,dtype=int)
    for row in data:
        root=row['root'].float();nxt=row['next'].float()
        t0,m0,h0=layout(row['root_visible']);t1,m1,h1=layout(row['visible'])
        cats=torch.empty(4,17,81,dtype=torch.long);copies=torch.empty_like(nxt)
        for k in range(4):
            for a in range(17):
                src=source(t0,t1[k,a]);copies[k,a]=torch.where((src>=0)[:,None],root[src.clamp_min(0)],torch.zeros_like(root))
                for p in range(81):
                    c=5 if p>=63 and (h1[k,a]!=h0).any() else 6 if p>=63 else 4 if p==31 else 1 if src[p]<0 else 3 if t1[k,a,p]!=t0[src[p]] else 2 if m1[k,a,p]!=m0[src[p]] else 0
                    cats[k,a,p]=c
        live=(~row['dead']).unsqueeze(-1).expand(-1,-1,81)
        for c in range(7):cellcounts[c]+=int(((cats==c)&live).sum())
        for name,values,base in [('raw',nxt,copies),('kernel',phi(nxt),phi(copies))]:
            change=(values-base).square().sum(-1)
            centered=values-values.mean(1,keepdim=True)
            energy=centered.square().sum(-1)
            # Cross-key contrast norm, unbiased if keys are independent conditional on root.
            xx=(centered.sum(0).square().sum()-centered.square().sum())/(4*3*17*81)
            cross[name].append(float(xx))
            for c in range(7):
                mask=(cats==c)&live
                result[name]['copy_change'][c]+=float(change[mask].sum())
                result[name]['action_center_energy'][c]+=float(energy[mask].sum())
    out=dict(roots=32,independent_episode_seeds=32,bandwidth_train_only=bandwidth,
        rff_bandwidths=[bandwidth/8,bandwidth/2,2*bandwidth],random_features_per_scale=64,metrics={},
        cell_share=dict(zip(CATS,(cellcounts/cellcounts.sum()).tolist())),
        cross_key_action_contrast={n:dict(mean=float(np.mean(v)),negative_root_estimates=int((np.array(v)<0).sum())) for n,v in cross.items()},
        interpretation='Target geometry only, not gradients or a learned performance result; action-centered features at fixed screen coordinates include camera effects; HUD label is coarse whole-frame-any-value-change.',
        source_sha256=sha(__file__),plan_sha256=sha(HERE/'MEASUREMENT_PLAN.md'),
        data_sha256=sha(HERE/'raw_forks.pt'),train_calibration_sha256=sha(trainpath),elapsed_seconds=time.time()-started)
    for n,d in result.items():out['metrics'][n]={m:dict(zip(CATS,(v/v.sum()).tolist())) for m,v in d.items()}
    assert not torch.cuda.is_initialized();write(HERE/'geometry_results.json',out);print(json.dumps(out),flush=True)

if __name__=='__main__':run()
