"""Cache-only subgroup and paired episode-bootstrap audit; no BN fitting.

Normalization moments are the previously frozen TRAIN-only estimates. Reader
lambdas were chosen on FIT episodes in calibration_cpu.py, never TEST. These
intervals describe this bounded diagnostic panel, not training-seed robustness.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['EVAL_DEVICE']='cpu'
import json
from pathlib import Path
import sys
import torch
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import calibration_cpu as C
from d4mj.lewm import LeWMProjector


def weighted_ap_draws(score,label,episode_index,counts):
    order=score.argsort(descending=True)
    ss=score[order]
    end=torch.cat([ss[1:]!=ss[:-1],torch.tensor([True])])
    labels=label[order].double()
    index=episode_index[order]
    all_values=[]
    for chunk in counts.split(32):
        w=chunk[:,index].double()
        tp=(w*labels).cumsum(1)[:,end]
        n=w.cumsum(1)[:,end]
        delta=tp-torch.cat([torch.zeros(len(chunk),1),tp[:,:-1]],1)
        ap=((tp/n.clamp_min(1))*delta).sum(1)/tp[:,-1].clamp_min(1)
        ap[tp[:,-1]==0]=float('nan')
        all_values.append(ap)
    return torch.cat(all_values)


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    cache=torch.load(C.OUT/'tokens_cache.pt',map_location='cpu',weights_only=False,mmap=True)
    stat=torch.load(C.OUT/'train_statistics.pt',map_location='cpu',weights_only=False)
    cal=json.loads((C.OUT/'calibration.json').read_text())
    ck=torch.load(C.CK,map_location='cpu',weights_only=False,mmap=True)
    proj=LeWMProjector(192,C.load_recipe(C.ROOT/'d4mj/recipes/lewm_mamba_raw.json').encoder).eval()
    proj.load_state_dict(ck['patch_proj'])
    bn=proj[1]
    def norm(h,m):return (h-m['mean'])/(m['var']+bn.eps).sqrt()*bn.weight+bn.bias
    def feature(data,name):
        out=[]
        for i in range(0,len(data['tokens']),32):
            t=data['tokens'][i:i+32]
            if name=='backbone_ln':z=F.layer_norm(t,(192,))
            else:
                h=proj[0](t)
                if name in ('saved','saved_no_gelu'):u=norm(h,stat['saved'])
                elif name=='train_brightness':
                    bins=torch.bucketize(data['brightness'][i:i+32],stat['brightness_boundaries'])
                    u=torch.empty_like(h)
                    for b in range(3):u[bins==b]=norm(h[bins==b],stat['stats'][f'bright{b}'])
                else:u=norm(h,stat['stats'][name[6:]])
                z=proj[3](u if name=='saved_no_gelu' else F.gelu(u))
            out.append(z.half()[:,:63].reshape(-1,192).float())
        return torch.cat(out)
    yf=(cache['fit']['vis'][:,1071:1512].reshape(-1,63,7)[...,:2]>0).reshape(-1,2)
    yt=(cache['test']['vis'][:,1071:1512].reshape(-1,63,7)[...,:2]>0).reshape(-1,2)
    episodes=cache['test']['episode']
    unique=sorted(set(episodes.tolist()))
    mapping={e:i for i,e in enumerate(unique)}
    epindex=torch.tensor([mapping[int(e)] for e in episodes]).repeat_interleave(63)
    g=torch.Generator().manual_seed(20261095)
    picks=torch.randint(len(unique),(500,len(unique)),generator=g)
    counts=torch.zeros(500,len(unique),dtype=torch.long)
    counts.scatter_add_(1,picks,torch.ones_like(picks))
    v=cache['test']['vis'].float()
    bins=torch.bucketize(cache['test']['brightness'],stat['brightness_boundaries'])
    frame_masks={'all':torch.ones(len(v),dtype=torch.bool),'day':v[:,1521]>=.5,'night':v[:,1521]<.5,
                 'awake':v[:,1520]<=0,'sleep':v[:,1520]>0,
                 'progress_le128':cache['test']['age']<=128,'progress_gt128':cache['test']['age']>128}
    frame_masks.update({f'brightness{b}':bins==b for b in range(3)})
    result={'protocol':__doc__,'bootstrap_draws':500,'bootstrap_unit':'episode seed; paired cell-weighted AP',
            'test_episode_seeds':unique,'source_hashes':{str(p.relative_to(C.ROOT)):C.digest(p) for p in [Path(__file__),C.OUT/'calibration.json']},
            'variants':{},'paired_difference_ci95':{}}
    all_scores={}
    draws={}
    names=('backbone_ln','saved','train_pooled','train_early128','train_brightness','saved_no_gelu')
    for name in names:
        xf,xt=feature(cache['fit'],name),feature(cache['test'],name)
        x,tx=C.design(xf),C.design(xt)
        a,b=x.T@x,x.T@yf.double()
        score=[]
        for col,nm in enumerate(('zombie','cow')):
            lam=cal['variants'][name]['ridge'][nm]['cv_lambda']
            score.append((tx@C.solve(a,b,lam))[:,col].float())
        scores=torch.stack(score,1)
        all_scores[name]=scores
        result['variants'][name]={}
        draws[name]=[]
        for col,nm in enumerate(('zombie','cow')):
            values=weighted_ap_draws(scores[:,col],yt[:,col],epindex,counts)
            draws[name].append(values)
            groups={}
            for group,frame_mask in frame_masks.items():
                mask=frame_mask.repeat_interleave(63)
                met=C.ranking(scores[mask,col],yt[mask,col])
                met.update(cells=int(mask.sum()),positive_cells=int(yt[mask,col].sum()),
                           episodes=len(set(episodes[frame_mask].tolist())),positive_episodes=len(set(episodes[(yt[:,col].view(-1,63).any(1))&frame_mask].tolist())))
                groups[group]=met
            finite=values[~values.isnan()]
            result['variants'][name][nm]={'subgroups':groups,'ap_ci95':[float(finite.quantile(q)) for q in (.025,.975)],'bootstrap_valid':len(finite)}
        print(name,json.dumps({m:result['variants'][name][m]['subgroups']['all'] for m in ('zombie','cow')}),flush=True)
    for name in names:
        if name=='saved':continue
        result['paired_difference_ci95'][name]={}
        for c,nm in enumerate(('zombie','cow')):
            diff=draws[name][c]-draws['saved'][c]
            diff=diff[~diff.isnan()]
            result['paired_difference_ci95'][name][nm]=[float(diff.quantile(q)) for q in (.025,.975)]
    torch.save({'scores':all_scores,'labels':yt,'episode_index':epindex,'frame_masks':frame_masks},C.OUT/'diagnostic_scores.pt')
    (C.OUT/'sensitivity.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':main()
