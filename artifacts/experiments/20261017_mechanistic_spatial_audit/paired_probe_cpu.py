"""Existing TRAIN forks -> external historical DEV, real frozen histories.

Fixed ridge diagnostic; never fit an encoder or world. Outcome is H1 health
loss, one paired random key. The external DEV collector differs from TRAIN.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['JAX_PLATFORMS']='cpu'
os.environ['OMP_NUM_THREADS']='2'
os.environ['MKL_NUM_THREADS']='2'
import hashlib,json,sys,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'artifacts/eda/mechanistic_spatial_audit_v1'
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'artifacts/experiments/20261016_independent_open_questions'))
from d4mj.config import load_recipe
from d4mj.lewm import LeWMEncoder
from sleep_coverage import health_templates
SEED=2026101709
LAMBDAS=(1e-5,1e-4,1e-3,1e-2,1e-1,1.)

def load(p):return torch.load(p,map_location='cpu',weights_only=False,mmap=True)
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()
def auc(s,y):
    pos=s[y]; neg=s[~y]
    if not len(pos) or not len(neg):return float('nan')
    d=pos[:,None]-neg[None,:]
    return float((d>0).float().mean()+.5*(d==0).float().mean())
def rootstats(s,y):
    binary=y>0
    v=torch.tensor([auc(ss,yy) for ss,yy in zip(s,binary)])
    chosen=s.argmin(1)
    regret=y.gather(1,chosen[:,None])[:,0]-y.min(1).values
    return v,regret
def summary(s,y,episodes):
    v,r=rootstats(s,y); opp=torch.isfinite(v)
    return dict(roots=len(y),opportunity_roots=int(opp.sum()),opportunity_episodes=len(set(np.array(episodes)[opp.numpy()].tolist())),
                within_root_auc=float(v[opp].mean()) if opp.any() else None,
                mean_health_regret=float(r.mean()),opportunity_health_regret=float(r[opp].mean()) if opp.any() else None,
                damage_rate_selected=float((y.gather(1,s.argmin(1)[:,None])>0).float().mean()))

def select():
    tr=[]
    for p in sorted((ROOT/'artifacts/eda/latent_forks').glob('shard-*.pt')):
        for i,r in enumerate(load(p)):tr.append((p,i,r))
    dv=[]
    for p in sorted((ROOT/'artifacts/eda/deeppanel_dev_v1').glob('seed-*.pt')):
        for i,r in enumerate(load(p)):dv.append((p,i,r))
    g=torch.Generator().manual_seed(SEED)
    tri=torch.randperm(len(tr),generator=g)[:512].tolist()
    dvi=torch.randperm(len(dv),generator=g)[:200].tolist()
    tr=[tr[i] for i in tri];dv=[dv[i] for i in dvi]
    ids=dict(train=[dict(file=str(p.relative_to(ROOT)),index=i,shard=r['shard'],slot=r['slot'],t=r['t']) for p,i,r in tr],
             dev=[dict(file=str(p.relative_to(ROOT)),index=i,seed=r['seed'],step=r['step']) for p,i,r in dv],
             script_sha256=sha(__file__),protocol_sha256=sha(Path(__file__).parent/'PROTOCOL.md'),
             fixed_selection_seed=SEED,train_sampling='ordinary512, no event enrichment',dev_sampling='ordinary200, no outcome selection')
    (OUT/'paired_ids.json').write_text(json.dumps(ids,indent=2)+'\n')
    return tr,dv,ids

def data(tr,dv):
    manifest=json.loads((ROOT/'artifacts/craftax_support_v2/manifest.json').read_text())
    rgb=[];y=[];ep=[]
    for p,i,r in tr:
        src=load(ROOT/'artifacts/craftax_support_v2'/manifest['shards'][r['shard']]['file'])['episodes'][r['slot']]
        assert src['split']=='train' and r['t']>=1
        rgb.append(src['observations'][r['t']-1:r['t']+1].clone())
        y.append((-r['health'].float()).clamp_min(0));ep.append(src['episode_id'])
    templates=health_templates().astype(np.int16)
    drgb=[];dy=[];dep=[]
    for p,i,r in dv:
        drgb.append(r['frames'][-2:].clone())
        hud=r['depth_frames'][:,0,49:56,:7].numpy().astype(np.int16)
        dist=np.abs(hud[:,None]-templates[None]).sum((2,3,4))
        assert not dist.min(1).any(),'DEV health template mismatch'
        h0=round(float(r['visible'][1512])*9)
        dy.append((h0-torch.from_numpy(dist.argmin(1))).clamp_min(0).float())
        dep.append(f"dev-bc:{r['seed']}")
    return dict(train_frames=torch.stack(rgb),dev_frames=torch.stack(drgb),y=torch.stack(y),yt=torch.stack(dy),episode=ep,dev_episode=dep)

@torch.no_grad()
def extract(d):
    path=OUT/'paired_features.pt'
    if path.exists():
        z=load(path);assert z['ids_sha256']==sha(OUT/'paired_ids.json');return z
    config=load_recipe(ROOT/'d4mj/recipes/lewm_mamba_raw.json')
    z={k:d[k] for k in ('y','yt','episode','dev_episode')};z['ids_sha256']=sha(OUT/'paired_ids.json')
    z['checkpoint_sha256']={}
    for arm,path in [('raw',ROOT/'artifacts/lewm_m4_canonical/raw/joint/step-010000.pt'),('mop',ROOT/'artifacts/eda/spatial_encoder_v1/stage2_mop_sig_s1/step-010000.pt')]:
        ck=load(path);enc=LeWMEncoder(config).freeze()
        enc.load_state_dict(ck['modules']['encoder'] if arm=='raw' else ck['encoder'])
        z['checkpoint_sha256'][arm]=sha(path)
        for part in ('train','dev'):
            frames=d[part+'_frames'].flatten(0,1);tokens=[]
            for i in range(0,len(frames),32):
                tok=enc._hidden(frames[i:i+32,None])[2].float()
                tokens.append(F.layer_norm(tok,(192,)).half())
            z[arm+'_'+part]=torch.cat(tokens).reshape(-1,2*81*192)
            print('paired_features',arm,part,len(tokens),flush=True)
        del enc,ck
    torch.save(z,OUT/'paired_features.pt');return z

def kern(x,xt,ids):
    mu=x[ids].mean(0);xx=x[ids]-mu;tt=xt-mu
    scale=float(xx.square().sum(1).mean());scale=max(scale,1e-12)
    return (xx@xx.T/scale).double()+1,(tt@xx.T/scale).double()+1

def fit(k,y,lam):return torch.linalg.solve(k+lam*k.diag().mean()*torch.eye(len(k),dtype=k.dtype),y.double())

def main():
    torch.set_num_threads(2);start=time.time();tr,dv,ids=select();d=data(tr,dv);z=extract(d)
    y,yt=z['y'],z['yt'];eps=z['episode'];deps=z['dev_episode']
    ue=sorted(set(eps));order=torch.randperm(len(ue),generator=torch.Generator().manual_seed(SEED+1)).tolist()
    foldmap={ue[j]:i%3 for i,j in enumerate(order)};fold=torch.tensor([foldmap[e] for e in eps])
    assert set(eps).isdisjoint(deps)
    out=dict(cpu_only=True,threads=2,protocol_sha256=sha(Path(__file__).parent/'PROTOCOL.md'),script_sha256=sha(__file__),
             ids_sha256=sha(OUT/'paired_ids.json'),checkpoint_sha256=z['checkpoint_sha256'],
             feature_stage='two real frames, frozen backbone+extraLN+FP16, no patch projector',
             target='H1 shown-health loss; one shared random key per root across17actions; includes fatal outcomes',
             distribution='TRAIN nativePPOsupport band-stratified forks -> DEV legacyBC damaging-choice collector; no matched-collector claim',
             train=dict(roots=len(y),episodes=len(set(eps)),opportunity_roots=int(((y>0).any(1)&(y==0).any(1)).sum()),
                        damaging_action_units=int((y>0).sum())),dev=dict(roots=len(yt),episodes=len(set(deps)),damaging_action_units=int((yt>0).sum())),
             results={},limitations=['Two-frame history may omit cooldown information.','One paired random key does not estimate stochastic outcome probabilities.','A negative is fixed-reader accessibility, not information absence.','NativeTRAIN vs BCDEV collector shift is confounded; TRAIN episode CV is separately reported.'])
    scores={}
    prior=y.mean(0)[None].expand(len(yt),-1);scores['action_prior']=prior
    out['results']['action_prior']=summary(prior,yt,deps)
    scores['root_only_constant']=torch.zeros_like(yt);out['results']['root_only_constant']=summary(scores['root_only_constant'],yt,deps)
    # Root centering is fixed before fits; it removes between-root danger.
    yc=y-y.mean(1,keepdim=True)
    for arm in ('raw','mop'):
        x=z[arm+'_train'].float();xt=z[arm+'_dev'].float();cv={}
        for lam in LAMBDAS:
            vals=[]
            for f in range(3):
                ii=(fold!=f).nonzero()[:,0];jj=(fold==f).nonzero()[:,0]
                k,kt=kern(x,x[jj],ii);s=(kt@fit(k,yc[ii],lam)).float()
                v,_=rootstats(s,y[jj]);vals.extend(v[torch.isfinite(v)].tolist())
            cv[str(lam)]=float(np.mean(vals)) if vals else None
        chosen=max(LAMBDAS,key=lambda l:cv[str(l)])
        k,kt=kern(x,xt,torch.arange(len(x)));s=(kt@fit(k,yc,chosen)).float();scores[arm]=s
        out['results'][arm]=dict(cv_lambda=chosen,cv_within_root_auc=cv,**summary(s,yt,deps))
        print('paired_result',arm,json.dumps(out['results'][arm]),flush=True)
    # Paired episode bootstrap: same sampled episodes for every score.
    u=sorted(set(deps));g=torch.Generator().manual_seed(SEED+2)
    draw=torch.randint(len(u),(1000,len(u)),generator=g)
    av={k:rootstats(s,yt)[0] for k,s in scores.items()};reg={k:rootstats(s,yt)[1] for k,s in scores.items()}
    bs={k:[] for k in scores};br={k:[] for k in scores}
    idxmap=[torch.tensor([i for i,e in enumerate(deps) if e==q]) for q in u]
    for dd in draw:
        ii=torch.cat([idxmap[j] for j in dd.tolist()])
        for name in scores:
            vv=av[name][ii];vv=vv[torch.isfinite(vv)]
            bs[name].append(float(vv.mean()) if len(vv) else float('nan'))
            br[name].append(float(reg[name][ii].mean()))
    out['paired_bootstrap_95ci']={}
    for a,b in [('mop','raw'),('raw','action_prior'),('mop','action_prior')]:
        delta=np.array(bs[a])-np.array(bs[b]);rd=np.array(br[a])-np.array(br[b])
        out['paired_bootstrap_95ci'][a+'_minus_'+b]=dict(within_root_auc=np.nanquantile(delta,[.025,.975]).tolist(),health_regret=np.quantile(rd,[.025,.975]).tolist())
    out['elapsed_s']=time.time()-start
    torch.save(dict(scores=scores,target=yt,episodes=deps),OUT/'paired_scores.pt')
    (OUT/'paired_results.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print(json.dumps(out,indent=2),flush=True)

if __name__=='__main__':main()
