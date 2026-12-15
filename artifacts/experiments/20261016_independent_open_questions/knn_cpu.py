"""One fixed nonlinear accessibility control; see PROTOCOL.md. No model training.
Uses only a previously opened frozen audit cache and saved checkpoint. No GPU,
BN calibration, new frame extraction, protocol modification or test selection.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['EVAL_DEVICE']='cpu'
import hashlib
import json
from pathlib import Path
import sys
import time
import torch
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from d4mj.config import load_recipe
from d4mj.lewm import LeWMProjector

BASE=ROOT/'artifacts/eda/spatial_bn_audit_v1'
OUT=ROOT/'artifacts/eda/independent_open_questions_v1'
CHECKPOINT=ROOT/'artifacts/eda/spatial_encoder_v1/stage2_mop_sig_s1/step-010000.pt'
K=5


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def rank_metrics(score,label):
    label=label.bool()
    npos,nneg=int(label.sum()),int((~label).sum())
    if not npos or not nneg:return {'ap':None,'auc':None,'positive':npos,'total':len(label)}
    order=score.argsort(descending=True)
    ss,ll=score[order],label[order].double()
    end=torch.cat([ss[1:]!=ss[:-1],torch.tensor([True])])
    tp=ll.cumsum(0)[end]
    seen=torch.arange(1,len(ll)+1,dtype=torch.float64)[end]
    delta=tp-torch.cat([torch.zeros(1),tp[:-1]])
    return {'ap':float(((tp/seen)*delta).sum()/npos),
            'auc':float(torch.trapezoid(torch.cat([torch.zeros(1),tp/npos]),torch.cat([torch.zeros(1),(seen-tp)/nneg]))),
            'positive':npos,'total':len(label)}


def whiten(fit,test):
    mean=fit.double().mean(0)
    x=fit.double()-mean
    cov=x.T@x/len(x)
    vals,vec=torch.linalg.eigh(cov)
    floor=1e-4*vals.mean()
    transform=vec/vals.clamp_min(floor).sqrt()[None]
    return (x@transform).float(),((test.double()-mean)@transform).float(),{'eigen_floor':float(floor),'clipped_eigenvalues':int((vals<floor).sum()),'min_eigenvalue':float(vals.min()),'max_eigenvalue':float(vals.max())}


def neighbours(query,fit,self_search=False):
    ids,distances=[],[]
    fn=fit.square().sum(1)
    for start in range(0,len(query),256):
        x=query[start:start+256]
        d=(x.square().sum(1)[:,None]+fn[None]-2*x@fit.T).clamp_min_(0)
        if self_search:
            d[torch.arange(len(x)),torch.arange(start,start+len(x))]=float('inf')
        values,index=d.topk(K,largest=False,sorted=True)
        ids.append(index);distances.append(values)
    return torch.cat(ids),torch.cat(distances)


def vote(index,distance,label):
    w=1/(distance+1e-6*192)
    return (w[...,None]*label[index].float()).sum(1)/w.sum(1)[:,None]


def weighted_ap(score,label,episode_index,counts):
    order=score.argsort(descending=True)
    ss=score[order]
    end=torch.cat([ss[1:]!=ss[:-1],torch.tensor([True])])
    ll=label[order].double();ep=episode_index[order]
    result=[]
    for chunk in counts.split(32):
        w=chunk[:,ep].double()
        tp=(w*ll).cumsum(1)[:,end];n=w.cumsum(1)[:,end]
        dtp=tp-torch.cat([torch.zeros(len(chunk),1),tp[:,:-1]],1)
        ap=((tp/n.clamp_min(1))*dtp).sum(1)/tp[:,-1].clamp_min(1)
        ap[tp[:,-1]==0]=float('nan')
        result.append(ap)
    return torch.cat(result)


@torch.no_grad()
def main():
    torch.set_num_threads(4)
    started=time.time();OUT.mkdir(parents=True,exist_ok=True)
    cache=torch.load(BASE/'tokens_cache.pt',map_location='cpu',weights_only=False,mmap=True)
    ck=torch.load(CHECKPOINT,map_location='cpu',weights_only=False,mmap=True)
    proj=LeWMProjector(192,load_recipe(ROOT/'d4mj/recipes/lewm_mamba_raw.json').encoder).eval()
    proj.load_state_dict(ck['patch_proj'])
    fit,test=cache['fit'],cache['test']
    assert set(fit['episode'].tolist()).isdisjoint(test['episode'].tolist())
    yf=(fit['vis'][:,1071:1512].reshape(-1,63,7)[...,:2]>0).reshape(-1,2)
    yt=(test['vis'][:,1071:1512].reshape(-1,63,7)[...,:2]>0).reshape(-1,2)
    eps=sorted(set(test['episode'].tolist()));mapping={e:i for i,e in enumerate(eps)}
    epi=torch.tensor([mapping[int(e)] for e in test['episode']]).repeat_interleave(63)
    picks=torch.randint(len(eps),(500,len(eps)),generator=torch.Generator().manual_seed(20261097))
    counts=torch.zeros(500,len(eps),dtype=torch.long)
    counts.scatter_add_(1,picks,torch.ones_like(picks))
    masks={'all':torch.ones(len(yt),dtype=torch.bool),'awake':(test['vis'][:,1520]<=0).repeat_interleave(63),'sleep':(test['vis'][:,1520]>0).repeat_interleave(63)}
    previous=json.loads((BASE/'calibration.json').read_text())
    result={'protocol':(Path(__file__).parent/'PROTOCOL.md').read_text(),'device':'cpu','threads':4,'k':K,
            'input_hashes':{str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),Path(__file__).parent/'PROTOCOL.md',BASE/'tokens_cache.pt',CHECKPOINT]},
            'fit_frames':len(fit['tokens']),'test_frames':len(test['tokens']),'fit_episodes':len(set(fit['episode'].tolist())),'test_episodes':len(eps),
            'fit_positive':yf.sum(0).tolist(),'test_positive':yt.sum(0).tolist(),'stages':{},'matched_previous_ridge':{k:previous['variants'][k]['ridge'] for k in ('backbone_ln','saved')}}
    outputs={};boots={}
    for name in ('backbone_ln','deployed'):
        features={}
        for part,data in [('fit',fit),('test',test)]:
            out=[]
            for t in data['tokens'].split(64):
                z=F.layer_norm(t,(192,)) if name=='backbone_ln' else proj(t.reshape(-1,192)).reshape(t.shape)
                out.append(z.half().float()[:,:63].reshape(-1,192))
            features[part]=torch.cat(out)
        xf,xt,whitening=whiten(features['fit'],features['test'])
        nn,dd=neighbours(xt,xf)
        ni,di=neighbours(xf,xf,True)
        sf,st=vote(ni,di,yf),vote(nn,dd,yf)
        outputs[name]=st;boots[name]=[]
        row={'whitening_fit_only':whitening,'metrics':{},'nearest_fit_squared_distance_median':float(dd[:,0].median())}
        for c,nm in enumerate(('zombie','cow')):
            metrics={}
            threshold=float(sf[:,c].sort(descending=True).values[max(int(yf[:,c].sum())-1,0)])
            for group,mask in masks.items():
                m=rank_metrics(st[mask,c],yt[mask,c]);pred=st[mask,c]>threshold
                tp=int((pred&yt[mask,c]).sum())
                m.update(threshold_fit_LOO=threshold,precision=tp/max(int(pred.sum()),1),recall=tp/max(int(yt[mask,c].sum()),1))
                metrics[group]=m
            b=weighted_ap(st[:,c],yt[:,c],epi,counts);boots[name].append(b)
            finite=b[~b.isnan()]
            row['metrics'][nm]={'groups':metrics,'ap_episode_ci95':[float(finite.quantile(q)) for q in (.025,.975)]}
        if name=='deployed':
            permutation=torch.randperm(len(yf),generator=torch.Generator().manual_seed(20261096))
            random_scores=vote(nn,dd,yf[permutation])
            row['shuffled_fit_labels']={nm:rank_metrics(random_scores[:,c],yt[:,c]) for c,nm in enumerate(('zombie','cow'))}
        result['stages'][name]=row
        result['elapsed_seconds']=time.time()-started
        (OUT/'knn.json').write_text(json.dumps(result,indent=2)+'\n')
        print(name,json.dumps({nm:row['metrics'][nm]['groups'] for nm in ('zombie','cow')}),flush=True)
    result['paired_backbone_minus_deployed_ap_ci95']={}
    for c,nm in enumerate(('zombie','cow')):
        delta=boots['backbone_ln'][c]-boots['deployed'][c];delta=delta[~delta.isnan()]
        result['paired_backbone_minus_deployed_ap_ci95'][nm]=[float(delta.quantile(q)) for q in (.025,.975)]
    result['elapsed_seconds']=time.time()-started
    (OUT/'knn.json').write_text(json.dumps(result,indent=2)+'\n')
    torch.save({'test_scores':outputs,'test_labels':yt,'test_episode_index':epi},OUT/'knn_scores.pt')
    print('complete',round(result['elapsed_seconds'],2),flush=True)


if __name__=='__main__':main()
