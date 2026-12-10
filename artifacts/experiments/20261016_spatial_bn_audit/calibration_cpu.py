"""Bounded frozen R58 normalization audit. CPU only, inference, no world updates.

All BN replacement moments come exclusively from eight TRAIN JointSampler
batches. No diagnosis FIT or TEST moments are installed in a normalization.
Diagnosis FIT labels fit evaluation readers; episode-grouped FIT CV picks their
ridge regularization. TEST is used only for reporting. All fixed normalization
variants are reported, not selected by TEST. Population/early/source/brightness
variants are diagnostic controls, not a claim of an already repaired world.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['EVAL_DEVICE'] = 'cpu'
os.environ.setdefault('TRITON_F32_DEFAULT', 'ieee')
import hashlib
import json
import sys
import time
from pathlib import Path

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/'artifacts/experiments/20261016_spatial_encoder'))
from d4mj.config import load_recipe
from d4mj.data import EpisodeCorpus, JointSampler, load_episodes
from spatial_eval import PatchState

OUT = ROOT/'artifacts/eda/spatial_bn_audit_v1'
CK = ROOT/'artifacts/eda/spatial_encoder_v1/stage2_mop_sig_s1/step-010000.pt'
SPLIT = ROOT/'artifacts/eda/spatial_encoder_v1/split_v2.json'
LAMBDAS = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1)


def digest(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def ranking(score, label):
    order = score.argsort(descending=True)
    ss, ll = score[order], label[order].double()
    end = torch.cat([ss[1:] != ss[:-1], torch.tensor([True])])
    tp = ll.cumsum(0)[end]
    seen = torch.arange(1, len(ll)+1, dtype=torch.float64)[end]
    fp = seen-tp
    positive, negative = int(label.sum()), int((~label.bool()).sum())
    if positive == 0 or negative == 0:
        return {'ap':None,'auc':None}
    delta = tp-torch.cat([torch.zeros(1),tp[:-1]])
    ap = ((tp/seen)*delta).sum()/positive
    auc = torch.trapezoid(torch.cat([torch.zeros(1),tp/positive]),torch.cat([torch.zeros(1),fp/negative]))
    return dict(ap=float(ap),auc=float(auc))


def design(x):
    return torch.cat([x.double(),torch.ones(len(x),1,dtype=torch.float64)],1)


def solve(a,b,lam):
    return torch.linalg.solve(a+lam*torch.trace(a)/len(a)*torch.eye(len(a),dtype=a.dtype),b)


def probes(xf,xt,yf,yt,groups,standardize=False):
    if standardize:
        mu,sd=xf.mean(0),xf.std(0).clamp_min(1e-5)
        xf,xt=(xf-mu)/sd,(xt-mu)/sd
    x,tx=design(xf),design(xt)
    y=yf.double()
    seeds=sorted(set(groups.tolist()))
    perm=torch.randperm(len(seeds),generator=torch.Generator().manual_seed(20261091))
    mapping={seeds[j]:i%3 for i,j in enumerate(perm.tolist())}
    fold=torch.tensor([mapping[int(g)] for g in groups])
    aa=[x[fold==k].T@x[fold==k] for k in range(3)]
    bb=[x[fold==k].T@y[fold==k] for k in range(3)]
    a,b=sum(aa),sum(bb)
    cv={}
    for lam in LAMBDAS:
        per=[]
        for k in range(3):
            w=solve(a-aa[k],b-bb[k],lam)
            score=(x[fold==k]@w).float()
            per.append([ranking(score[:,c],yf[fold==k,c])['ap'] for c in range(2)])
        cv[str(lam)]=[sum(row[c] for row in per)/3 for c in range(2)]
    result={}
    for c,nm in enumerate(('zombie','cow')):
        chosen=max(LAMBDAS,key=lambda l:cv[str(l)][c])
        result[nm]={'cv_lambda':chosen,'cv_scores':{l:v[c] for l,v in cv.items()},'test':{}}
        for lam in (1e-2,chosen):
            w=solve(a,b,lam)
            sf,st=(x@w)[:,c].float(),(tx@w)[:,c].float()
            met=ranking(st,yt[:,c])
            threshold=float(sf.sort(descending=True).values[max(int(yf[:,c].sum())-1,0)])
            pr=st>threshold
            tp=int((pr&yt[:,c].bool()).sum())
            met.update(threshold=threshold,precision=tp/max(int(pr.sum()),1),recall=tp/max(int(yt[:,c].sum()),1))
            result[nm]['test'][str(lam)]=met
    return result


class Moments:
    def __init__(self,d=2048):
        self.n=0
        self.s=torch.zeros(d,dtype=torch.float64)
        self.q=torch.zeros(d,dtype=torch.float64)
    def add(self,x):
        x=x.reshape(-1,x.shape[-1]).double()
        self.n+=len(x)
        self.s+=x.sum(0)
        self.q+=x.square().sum(0)
    def values(self):
        mean=self.s/self.n
        var=(self.q/self.n-mean.square()).clamp_min(1e-8)
        return {'count':self.n,'mean':mean.float(),'var':var.float()}


@torch.no_grad()
def extract(enc,frames):
    out=[]
    for i in range(0,len(frames),64):
        out.append(enc._hidden(frames[i:i+64,None])[2].float())
    return torch.cat(out)


def brightness(frames):
    return frames[:,:49].float().mean((1,2,3))/255


def gather():
    config=load_recipe(ROOT/'d4mj/recipes/lewm_mamba_raw.json')
    source_paths=[ROOT/'artifacts/craftax_expert_store_v1',ROOT/'artifacts/craftax_support_v2']
    parts=[load_episodes(p,verify=False) for p in source_paths]
    corpus=EpisodeCorpus(e for part in parts for e in part)
    meta={e.episode_id:(si,len(e),e.epsilon) for si,part in enumerate(parts) for e in part}
    sampler=JointSampler(corpus,config,torch.Generator().manual_seed(config.seed+1))
    batches=[sampler.sample() for _ in range(8)]
    train=dict(frames=torch.cat([b.frames.flatten(0,1) for b in batches]),
               age=torch.cat([(b.starts[:,None]+torch.arange(4)[None]).flatten() for b in batches]),
               source=torch.tensor([meta[eid][0] for b in batches for eid in b.episode_ids for _ in range(4)]),
               episode=[eid for b in batches for eid in b.episode_ids for _ in range(4)],
               starts=[b.starts.tolist() for b in batches],
               actions=torch.cat([b.actions for b in batches]))
    records=[]
    for f in sorted((ROOT/'artifacts/eda/diagnosis_futures_v1').glob('seed-*.pt')):
        rows=torch.load(f,map_location='cpu',weights_only=False,mmap=True)
        for r in rows:
            alive=int((~r['future_dead'][0]).long().cumprod(0).sum())
            times=[t for t in (4,8,12,16) if t<=alive]
            records.append(dict(seed=r['seed'],step=r['step'],
                                frames=torch.cat([r['context'][-1:],r['future_frames'][0,[t-1 for t in times]]]).clone(),
                                vis=torch.cat([r['root_visible'][None],r['future_visible'][0,[t-1 for t in times]]]).clone(),
                                age=torch.tensor([r['step']]+[r['step']+t for t in times])))
    split=json.loads(SPLIT.read_text())
    data={'train':train}
    for part,indices in [('fit',split['fit'][:120]),('test',split['test'])]:
        data[part]=dict(frames=torch.cat([records[i]['frames'] for i in indices]),
                        vis=torch.cat([records[i]['vis'] for i in indices]),
                        age=torch.cat([records[i]['age'] for i in indices]),
                        episode=torch.tensor([records[i]['seed'] for i in indices for _ in records[i]['frames']]),
                        root_indices=indices)
    assert set(data['fit']['episode'].tolist()).isdisjoint(data['test']['episode'].tolist())
    return data,source_paths


@torch.no_grad()
def main():
    torch.set_num_threads(4)
    OUT.mkdir(parents=True,exist_ok=True)
    started=time.time()
    data,sources=gather()
    ps=PatchState('spatial:'+str(CK))
    original={k:v.clone() for k,v in ps.proj.state_dict().items()}
    for part,values in data.items():
        values['brightness']=brightness(values['frames'])
        values['tokens']=extract(ps.enc,values['frames'])
        del values['frames']
        print('extracted',part,len(values['tokens']),round(time.time()-started,1),flush=True)
    # Cache only audit copies: no production checkpoint or probe is changed.
    torch.save(data,OUT/'tokens_cache.pt')
    print('cache_ready',OUT/'tokens_cache.pt',flush=True)
    tr=data['train']
    boundaries=torch.quantile(tr['brightness'],torch.tensor([1/3,2/3]))
    groups={k:Moments() for k in ('pooled','early128','late304','expert','support','bright0','bright1','bright2','map','hud')}
    bn=ps.proj[1]
    saved={'mean':bn.running_mean.clone(),'var':bn.running_var.clone()}
    ema={k:v.clone() for k,v in saved.items()}
    ema_batch=[]
    for i in range(0,len(tr['tokens']),512):
        tok=tr['tokens'][i:i+512]
        h=ps.proj[0](tok)
        age,src=tr['age'][i:i+512],tr['source'][i:i+512]
        bi=torch.bucketize(tr['brightness'][i:i+512],boundaries)
        groups['pooled'].add(h)
        for name,mask in [('early128',age<=128),('late304',age>304),('expert',src==0),('support',src==1)]+[(f'bright{b}',bi==b) for b in range(3)]:
            if mask.any():groups[name].add(h[mask])
        groups['map'].add(h[:,:63]);groups['hud'].add(h[:,63:])
        mean=h.mean((0,1));var=h.reshape(-1,2048).var(0)
        ema['mean']=.9*ema['mean']+.1*mean
        ema['var']=.9*ema['var']+.1*var
        ema_batch.append({'mean_abs_gap_std':float(((mean-saved['mean']).abs()/saved['var'].sqrt()).mean()),'std_ratio':float((var.sqrt()/saved['var'].sqrt()).mean())})
    stats={k:v.values() for k,v in groups.items()}
    stat_file={'stats':stats,'saved':saved,'ema8':ema,'brightness_boundaries':boundaries,'train_only':True}
    torch.save(stat_file,OUT/'train_statistics.pt')
    result=dict(protocol=__doc__,checkpoint=str(CK.relative_to(ROOT)),checkpoint_sha256=digest(CK),
                source_manifests={str(p.relative_to(ROOT)):digest(p/'manifest.json') for p in sources},
                source_hashes={str(p.relative_to(ROOT)):digest(p) for p in [Path(__file__),ROOT/'d4mj/lewm.py',ROOT/'artifacts/experiments/20261016_spatial_encoder/spatial_eval.py']},
                train_frames=len(tr['tokens']),fit_frames=len(data['fit']['tokens']),test_frames=len(data['test']['tokens']),
                fit_episodes=len(set(data['fit']['episode'].tolist())),test_episodes=len(set(data['test']['episode'].tolist())),
                training_batch_gaps=ema_batch,brightness_boundaries=boundaries.tolist(),
                statistic_populations={k:v['count'] for k,v in stats.items()},variants={},distribution={},saturation={})
    diag={}
    for part in ('fit','test'):
        d=data[part]
        v=d['vis'].float()
        mob=(v[:,1071:1512].reshape(-1,63,7)[...,:2]>0)
        diag[part]={'labels':mob.flatten(0,1),'groups':d['episode'].repeat_interleave(63)}
    def normalize(h,mom):
        return (h-mom['mean'])/torch.sqrt(mom['var']+bn.eps)*bn.weight+bn.bias
    def transform(tok,br,name):
        h=ps.proj[0](tok)
        if name=='backbone_ln':return F.layer_norm(tok,(192,))
        if name=='saved':u=normalize(h,saved)
        elif name=='train_mean_only':u=normalize(h,dict(mean=stats['pooled']['mean'],var=saved['var']))
        elif name=='train_var_only':u=normalize(h,dict(mean=saved['mean'],var=stats['pooled']['var']))
        elif name=='train_ema8':u=normalize(h,ema)
        elif name=='train_map_hud':
            u=torch.cat([normalize(h[:,:63],stats['map']),normalize(h[:,63:],stats['hud'])],1)
        elif name=='train_brightness':
            bins=torch.bucketize(br,boundaries)
            u=torch.empty_like(h)
            for b in range(3):u[bins==b]=normalize(h[bins==b],stats[f'bright{b}'])
        elif name=='saved_no_gelu':return ps.proj[3](normalize(h,saved))
        else:u=normalize(h,stats[name[6:]])
        return ps.proj[3](F.gelu(u))
    names=['backbone_ln','saved','train_pooled','train_mean_only','train_var_only','train_ema8','train_early128','train_late304','train_expert','train_support','train_brightness','train_map_hud','saved_no_gelu']
    for name in names:
        z={}
        for part in ('fit','test'):
            d=data[part]
            z[part]=torch.cat([transform(d['tokens'][i:i+64],d['brightness'][i:i+64],name).half()[:,:63].reshape(-1,192).float() for i in range(0,len(d['tokens']),64)])
        result['variants'][name]={'ridge':probes(z['fit'],z['test'],diag['fit']['labels'],diag['test']['labels'],diag['fit']['groups'])}
        if name in ('backbone_ln','saved','train_pooled','train_early128','train_brightness','saved_no_gelu'):
            result['variants'][name]['standardized_ridge']=probes(z['fit'],z['test'],diag['fit']['labels'],diag['test']['labels'],diag['fit']['groups'],True)
        print(json.dumps({'variant':name,'zombie':result['variants'][name]['ridge']['zombie']['test'],'seconds':round(time.time()-started,1)}),flush=True)
        result['elapsed_seconds']=time.time()-started
        (OUT/'calibration.json').write_text(json.dumps(result,indent=2))
    # Analysis-only diagnostic moments: never installed into a normalization.
    for part in ('fit','test'):
        d=data[part]
        vv=d['vis'].float()
        mobs=(vv[:,1071:1512].reshape(-1,63,7)>0)
        masks={'all':None,'map':None,'hud':None,'map_empty':~mobs.any(-1),'zombie':mobs[...,0],'cow':mobs[...,1]}
        moments={k:Moments() for k in masks}
        sat={'elements':0,'u_lt_minus3':0,'derivative_abs_lt_01':0,'derivative_negative':0}
        for i in range(0,len(d['tokens']),32):
            h=ps.proj[0](d['tokens'][i:i+32])
            moments['all'].add(h);moments['map'].add(h[:,:63]);moments['hud'].add(h[:,63:])
            for k in ('map_empty','zombie','cow'):
                m=masks[k][i:i+32]
                if m.any():moments[k].add(h[:,:63][m])
            u=normalize(h,saved)
            derivative=.5*(1+torch.erf(u/2**.5))+u*torch.exp(-u.square()/2)/(2*torch.pi)**.5
            sat['elements']+=u.numel();sat['u_lt_minus3']+=int((u < -3).sum())
            sat['derivative_abs_lt_01']+=int((derivative.abs()<.1).sum())
            sat['derivative_negative']+=int((derivative<0).sum())
        result['saturation'][part]={k:(v/sat['elements'] if k!='elements' else v) for k,v in sat.items()}
        result['distribution'][part]={}
        for group,mo in moments.items():
            if not mo.n:continue
            val=mo.values()
            result['distribution'][part][group]={'patches':mo.n,'mean_abs_gap_over_saved_std':float(((val['mean']-saved['mean']).abs()/saved['var'].sqrt()).mean()),
                'std_ratio_to_saved':float((val['var'].sqrt()/saved['var'].sqrt()).mean()),
                'mean_gap_to_train_populations':{k:float(((val['mean']-v['mean']).abs()/saved['var'].sqrt()).mean()) for k,v in stats.items()}}
    result['original_projector_state_unchanged']=all(torch.equal(v,ps.proj.state_dict()[k]) for k,v in original.items())
    assert result['original_projector_state_unchanged']
    result['elapsed_seconds']=time.time()-started
    (OUT/'calibration.json').write_text(json.dumps(result,indent=2))
    print('complete',round(result['elapsed_seconds'],1),flush=True)


if __name__=='__main__':main()
