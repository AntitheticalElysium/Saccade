"""Protocol B: frozen native real-history prediction. CPU only; private artifacts.

The kernel is a finite linear/bilinear feature map, not a learned world model.
For centered, TRAIN-trace-scaled history Gram G, previous-action indicator P,
and current-action indicator A: H=G+P; full=H*(1+17*A)+A+1,
no_action=H+1, prior=A+1. All episode CV centering uses its fit fold only.
Exact-label history is a privileged diagnostic. No next frame enters prediction.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['EVAL_DEVICE'] = 'cpu'
os.environ['OMP_NUM_THREADS'] = '2'
os.environ['OPENBLAS_NUM_THREADS'] = '2'
os.environ['MKL_NUM_THREADS'] = '2'
os.environ.setdefault('TRITON_F32_DEFAULT', 'ieee')
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
OUT = ROOT / 'artifacts/eda/mechanistic_spatial_audit_v1'
BN = ROOT / 'artifacts/eda/spatial_bn_audit_v1'
ORACLE = ROOT / 'artifacts/eda/oracle_v1'
POOL = ROOT / 'artifacts/eda/levers_mamba_long_pools_v1/raw'
LEDGER = ROOT / 'artifacts/experiments/20260929_mamba_integration/long_ledger.jsonl'
CK = ROOT / 'artifacts/eda/spatial_encoder_v1/stage2_mop_sig_s1/step-010000.pt'
STORE = ROOT / 'artifacts/craftax_support_v2'
LAMBDAS = (1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.)
SEED, DRAWS = 2026101703, 500
sys.path.insert(0, str(ROOT))


def digest(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for x in iter(lambda: f.read(8 << 20), b''): h.update(x)
    return h.hexdigest()


def tensor_digest(x):
    return hashlib.sha256(x.contiguous().numpy().tobytes()).hexdigest()


def load(p):
    return torch.load(p, map_location='cpu', mmap=True, weights_only=False)


def write(name, obj):
    (OUT / name).write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')


def ap(score, label):
    score, label = score.reshape(-1).double(), label.reshape(-1).bool()
    if int(label.sum()) == 0: return None
    order = score.argsort(descending=True)
    s, y = score[order], label[order].double()
    end = torch.cat([s[1:] != s[:-1], torch.tensor([True])])
    tp = y.cumsum(0)[end]
    n = torch.arange(1, len(y) + 1, dtype=torch.float64)[end]
    return float(((tp/n)*(tp-torch.cat([torch.zeros(1), tp[:-1]]))).sum()/y.sum())


def group_folds(episodes):
    unique = sorted(set(episodes))
    order = torch.randperm(len(unique), generator=torch.Generator().manual_seed(SEED)).tolist()
    mapping = {unique[j]: i % 3 for i, j in enumerate(order)}
    return torch.tensor([mapping[e] for e in episodes])


def select():
    c = load(BN / 'tokens_cache.pt')['train']
    rows = [json.loads(l) for l in LEDGER.open()]
    valid = np.load(ORACLE / 'layouts_valid.npy', mmap_mode='r')
    by = {}
    for i, r in enumerate(rows):
        if valid[i]: by.setdefault(r['episode_id'], []).append((r['start'], i))
    chosen = []
    for j in range(len(c['actions'])):
        eid, start = c['episode'][4*j], int(c['age'][4*j])
        hit = [(s, i) for s, i in by.get(eid, []) if s <= start and start+3 <= s+63]
        if hit:
            s, i = hit[0]
            chosen.append(dict(cache_window=j, episode=eid, start=start, raw_row=i, offset=start-s))
    panel = load(ORACLE / 'panel.pt')
    train_eps = [r['episode'] for r in chosen]
    dev_eps = [r['episode_id'] for r in panel['roots']]
    assert len(chosen) == 285 and len(set(train_eps)) == 279
    assert len(dev_eps) == len(set(dev_eps)) == 200
    assert set(train_eps).isdisjoint(dev_eps)
    assert len({(r['episode'],r['start']) for r in chosen}) == len(chosen)
    ids = dict(train=chosen, dev=panel['roots'], train_frames='all four cached frames',
               scored_train_roots='local1 and2; targets2 and3',
               dev_frames='absolute root t-1,t,t+1,t+2 = panel indices14:18',
               scored_dev_roots='stored root t andt+1; targets t+1 andt+2')
    pin = {str(p.relative_to(ROOT)): digest(p) for p in
           [Path(__file__), HERE/'PROTOCOL.md', BN/'tokens_cache.pt', ORACLE/'panel.pt',
            ORACLE/'layouts_valid.npy', LEDGER, POOL/'manifest.json', POOL/'labels.pt', CK,
            STORE/'manifest.json']}
    ids['sources_sha256'] = pin
    ids['raw_token_sha256_declared_in_manifest'] = json.loads((POOL/'manifest.json').read_text()).get('tokens_sha256')
    ip = OUT/'native_ids.json'
    if ip.exists():
        old=json.loads(ip.read_text())
        if old != ids:
            # Recorded implementation-only correction:81 ceiling tokens vs63 labels.
            assert old == json.loads((OUT/'native_ids_pre_static_shape_fix.json').read_text())
            old['sources_sha256'][str(Path(__file__).relative_to(ROOT))]=pin[str(Path(__file__).relative_to(ROOT))]
            assert old == ids, 'anything beyond the documented private reader code changed'
            write('native_ids.json',ids)
    else: write('native_ids.json', ids)
    return c, rows, panel, ids


@torch.no_grad()
def features(c, rows, panel, ids):
    path = OUT/'native_features.pt'
    source_id = digest(OUT/'native_ids.json')
    if path.exists():
        x = load(path)
        if x['source_id'] != source_id:
            old=OUT/'native_ids_pre_static_shape_fix.json'
            assert x['source_id'] == digest(old)
            x['extraction_source_id_before_static_shape_fix']=x['source_id']
        return x
    labels = load(POOL/'labels.pt')
    raw = np.memmap(POOL/'tokens.f16', dtype=np.float16, mode='r', shape=(len(rows),64,81,192))
    lay = np.load(ORACLE/'layouts.npy', mmap_mode='r')
    tr, tm, yy, aa = [], [], [], []
    for r in ids['train']:
        i, q, j = r['raw_row'], r['offset'], r['cache_window']
        tr.append(torch.from_numpy(np.array(raw[i,q:q+4])))
        tm.append(F.layer_norm(c['tokens'][4*j:4*j+4],(192,)).half())
        yy.append(torch.from_numpy(np.array(lay[i,q:q+4,:,:2])).bool())
        a = labels['actions'][i,q:q+3]
        assert torch.equal(a,c['actions'][j]), 'TRAIN action alignment'
        aa.append(a.clone())
    from d4mj.config import load_recipe
    from d4mj.lewm import LeWMEncoder
    config = load_recipe(ROOT/'d4mj/recipes/lewm_mamba_raw.json')
    enc = LeWMEncoder(config).freeze()
    enc.load_state_dict(load(CK)['encoder'])
    assert not enc.training and not enc.backbone.training and not enc.projector.training
    sm = json.loads((STORE/'manifest.json').read_text())
    dm, selected_rgb_hash = [], hashlib.sha256()
    for i, r in enumerate(ids['dev']):
        payload = load(STORE/sm['shards'][r['shard']]['file'])
        ep = payload['episodes'][r['slot']]
        assert ep['episode_id'] == r['episode_id'] and ep['split'] == 'dev'
        t = r['t']
        frames = ep['observations'][t-1:t+3].clone()
        assert len(frames) == 4 and torch.equal(ep['actions_taken'][t-1:t+2].long(),panel['actions'][i,14:17])
        selected_rgb_hash.update(frames.numpy().tobytes())
        tok = enc._hidden(frames[:,None])[2].float()
        dm.append(F.layer_norm(tok,(192,)).half())
        if (i+1)%25 == 0: print(json.dumps(dict(stage='native_dev_encoding', roots=i+1,total=200)),flush=True)
        del payload, ep
    result = dict(source_id=source_id,
                  train={'raw':torch.stack(tr),'mop':torch.stack(tm),'labels':torch.stack(yy),'actions':torch.stack(aa)},
                  dev={'raw':panel['tokens'][:,14:18].clone(),'mop':torch.stack(dm),
                       'labels':panel['layouts'][:,14:18,:,:2].bool().clone(),'actions':panel['actions'][:,14:17].clone()},
                  selected_dev_rgb_sha256=selected_rgb_hash.hexdigest(), encoder_eval=True,
                  stage='extra per-token F.layer_norm then FP16; no patch projector',
                  selected_train_raw_token_sha256=tensor_digest(torch.stack(tr)),
                  selected_train_mop_token_sha256=tensor_digest(torch.stack(tm)))
    torch.save(result,path)
    return result


def transitions(part):
    y = torch.stack([part['labels'][:,2],part['labels'][:,3]],1).flatten(0,1)
    cur = torch.stack([part['labels'][:,1],part['labels'][:,2]],1).flatten(0,1)
    history = torch.stack([part['labels'][:,:2],part['labels'][:,1:3]],1).flatten(0,1)
    prev = torch.stack([part['actions'][:,0],part['actions'][:,1]],1).flatten()
    act = torch.stack([part['actions'][:,1],part['actions'][:,2]],1).flatten()
    return dict(y=y,cur=cur,lab_history=history.float().flatten(1),prev=prev,act=act)


def hist(part,key):
    z=part[key]
    return torch.stack([z[:,:2],z[:,1:3]],1).flatten(0,1).flatten(1).float()


def gram_features(x,xt):
    return (x@x.T/x.shape[1]).double(),(xt@x.T/x.shape[1]).double()


def centered(g,gx,train):
    """Center on fit rows and normalize their average squared feature norm to1."""
    a=g[train][:,train]
    row=a.mean(1); mu=float(a.mean())
    a=a-row[:,None]-row[None,:]+mu
    b=gx[:,train]
    b=b-b.mean(1)[:,None]-row[None,:]+mu
    scale=float(a.diag().mean())
    return a/max(scale,1e-12),b/max(scale,1e-12),scale


def kernels(g,gx,train,prev,act,px,ax,kind):
    a,b,scale=centered(g,gx,train)
    p=(prev[train,None]==prev[None,train]).double()
    pt=(px[:,None]==prev[None,train]).double()
    aa=(act[train,None]==act[None,train]).double()
    at=(ax[:,None]==act[None,train]).double()
    if kind=='prior': return aa+1,at+1,scale
    a,b=a+p,b+pt
    if kind=='no_action': return a+1,b+1,scale
    return a*(1+17*aa)+aa+1,b*(1+17*at)+at+1,scale


def eig_predict(k,kx,y,lams):
    v,u=torch.linalg.eigh(k)
    v=v.clamp_min(0)
    uy=u.T@y.double()
    return {l:(kx@u@(uy/(v[:,None]+l*float(k.diag().mean())))).float() for l in lams}


def fit_dual(g,gx,tr,te,fold,kind):
    n=len(tr['y']); y=tr['y'].flatten(1).float()
    cv={str(l):[] for l in LAMBDAS}
    for f in range(3):
        i=torch.nonzero(fold!=f)[:,0]; j=torch.nonzero(fold==f)[:,0]
        k,kx,_=kernels(g,g[j],i,tr['prev'],tr['act'],tr['prev'][j],tr['act'][j],kind)
        pp=eig_predict(k,kx,y[i],LAMBDAS)
        for l,p in pp.items():
            p=p.view(-1,63,2)
            cv[str(l)].append([ap(p[:,:,c],tr['y'][j,:,c]) for c in range(2)])
    values={l:float(np.mean(v)) for l,v in cv.items()}
    chosen=max(LAMBDAS,key=lambda l:values[str(l)])
    ii=torch.arange(n)
    k,kx,scale=kernels(g,gx,ii,tr['prev'],tr['act'],te['prev'],te['act'],kind)
    p=eig_predict(k,kx,y,[chosen])[chosen].view(-1,63,2)
    return p,dict(lambda_selected=chosen,cv_mean_ap=values,cv_fold_ap=cv,full_fit_history_trace_scale=scale,
                  kernel=kind,training_rows=n)


def static_ceiling(part,other,key,fold):
    """Token-local ridge; pooled63cells; next real frame only; separately labelled."""
    x=torch.stack([part[key][:,2,:63],part[key][:,3,:63]],1).flatten(0,1).float()
    xt=torch.stack([other[key][:,2,:63],other[key][:,3,:63]],1).flatten(0,1).float()
    yf=transitions(part)['y'].float()
    def fit(i,j,l):
        a=x[i].reshape(-1,192).double(); y=yf[i].reshape(-1,2).double()
        mu=a.mean(0); a=a-mu
        ys=y.mean(0); y=y-ys
        aa=a.T@a
        w=torch.linalg.solve(aa+l*torch.trace(aa)/192*torch.eye(192,dtype=torch.float64),a.T@y)
        return ((j.double()-mu)@w+ys).float()
    cv={str(l):[] for l in LAMBDAS}
    for f in range(3):
        i=torch.nonzero(fold!=f)[:,0]; j=torch.nonzero(fold==f)[:,0]
        for l in LAMBDAS:
            p=fit(i,x[j].reshape(-1,192),l)
            cv[str(l)].append([ap(p[:,c],yf[j,:,c]) for c in range(2)])
    vals={l:float(np.mean(v)) for l,v in cv.items()}; chosen=max(LAMBDAS,key=lambda l:vals[str(l)])
    p=fit(torch.arange(len(x)),xt.reshape(-1,192),chosen).view(-1,63,2)
    return p,dict(lambda_selected=chosen,cv_mean_ap=vals,scope='real-next token-local oracle ceiling, not prediction')


def ap_boot(score,label,episode,draws):
    """Exact episode-multiplicity AP with tie-grouped score levels."""
    order=score.argsort(descending=True)
    s,y,e=score[order],label[order].double(),episode[order]
    ends=torch.cat([s[1:]!=s[:-1],torch.tensor([True])])
    out=[]
    for i in range(0,len(draws),25):
        w=draws[i:i+25,e].double()
        tp=(w*y[None]).cumsum(1)[:,ends]; count=w.cumsum(1)[:,ends]
        d=tp-torch.cat([torch.zeros(len(w),1),tp[:,:-1]],1)
        value=((tp/count.clamp_min(1))*d).sum(1)/tp[:,-1].clamp_min(1)
        value[tp[:,-1]==0]=float('nan');out.append(value)
    return torch.cat(out)


def report(pred,tr,te,episodes,fitmeta):
    g=torch.Generator().manual_seed(SEED+1)
    draws=torch.stack([torch.bincount(torch.randint(200,(200,),generator=g),minlength=200) for _ in range(DRAWS)])
    # DEV roots are unique episodes, each contributes exactly two transition rows.
    epi=torch.arange(200).repeat_interleave(2)[:,None].expand(-1,63).reshape(-1)
    result={'models':{},'paired_ci95':{},'counts':{},'bootstrap_draws':DRAWS,'bootstrap_unit':'native DEV episode; paired multiplicities',
            'interpretation_limits':[
                '570 factual transitions from285 covered TRAINwindows/279episodes; support-v2 only, not full JointSampler population.',
                '200 previously examined DEVepisodes, two transitions per root; this is an exploratory diagnostic, not a fresh sealed test.',
                'Screen arrivals/vacating include camera motion and are not world-coordinate stochastic dynamics.',
                'Factual behavior-action supervision cannot establish counterfactual action consequences; per-action support is sparse.',
                'This fixed linear/bilinear probe is not a complete information test; negative with failed Raw control is inconclusive.',
                'No projector, world predictor, world optimization, simulator replay or new label annotation was used.']}
    boot={}
    for c,name in enumerate(('zombie','cow')):
        for subset in ('full','current_empty','current_occupied_vacate'):
            mask=torch.ones_like(te['cur'][:,:,c],dtype=torch.bool) if subset=='full' else (~te['cur'][:,:,c] if subset=='current_empty' else te['cur'][:,:,c])
            target=te['y'][:,:,c] if subset!='current_occupied_vacate' else ~te['y'][:,:,c]
            y=target[mask]; e=epi[mask.reshape(-1)]
            met=name+'/'+subset
            result['counts'][met]={'cells':len(y),'positives':int(y.sum()),'positive_episodes':len(set(e[y].tolist())),
                                   'prevalence':float(y.float().mean())}
            for nm,p in pred.items():
                s=p[:,:,c] if subset!='current_occupied_vacate' else 1-p[:,:,c]
                s=s[mask]
                a=ap(s,y)
                result['models'].setdefault(nm,{'fit':fitmeta.get(nm,{})})[met]={'ap':a}
                boot[nm,met]=ap_boot(s,y,e,draws)
    pairs=[('mop_full','raw_full'),('raw_full','raw_no_action'),('mop_full','mop_no_action'),
           ('raw_full','copy_exact'),('mop_full','copy_exact'),('raw_full','action_prior'),('mop_full','action_prior')]
    for a,b in pairs:
        out={}
        for met in result['counts']:
            delta=boot[a,met]-boot[b,met]; delta=delta[torch.isfinite(delta)]
            pa=result['models'][a][met]['ap'];pb=result['models'][b][met]['ap']
            out[met]={'delta_ap':None if pa is None or pb is None else pa-pb,
                      'ci95':None if len(delta)==0 else delta.quantile(torch.tensor([.025,.975],dtype=torch.float64)).tolist(),
                      'valid_draws':len(delta)}
        result['paired_ci95'][a+'_minus_'+b]=out
    result['train_counts']={'windows':285,'episodes':279,'transitions':len(tr['y']),
                            'action_counts':torch.bincount(tr['act'],minlength=17).tolist(),
                            'next_mob_cells':tr['y'].sum((0,1)).tolist()}
    result['dev_counts']={'episodes':200,'transitions':len(te['y']),
                          'action_counts':torch.bincount(te['act'],minlength=17).tolist()}
    return result


def main():
    torch.set_num_threads(2); torch.set_num_interop_threads(2)
    torch.set_float32_matmul_precision('highest')
    OUT.mkdir(parents=True,exist_ok=True); started=time.time()
    c,rows,panel,ids=select()
    print(json.dumps({'stage':'native_ids_frozen','ids_sha256':digest(OUT/'native_ids.json'),'script_sha256':digest(__file__)}),flush=True)
    f=features(c,rows,panel,ids); del c,panel
    tr,te=transitions(f['train']),transitions(f['dev'])
    episodes=[r['episode'] for r in ids['train'] for _ in range(2)]
    fold=group_folds(episodes)
    assert all(set(e for e,k in zip(episodes,fold.tolist()) if k==a).isdisjoint(e for e,k in zip(episodes,fold.tolist()) if k==b) for a,b in ((0,1),(0,2),(1,2)))
    pred,meta={},{}
    for arm in ('raw','mop'):
        g,gx=gram_features(hist(f['train'],arm),hist(f['dev'],arm))
        for kind in ('full','no_action'):
            nm=arm+'_'+kind
            pred[nm],meta[nm]=fit_dual(g,gx,tr,te,fold,kind)
            print(json.dumps({'stage':'native_fitted','name':nm,'lambda':meta[nm]['lambda_selected'],'elapsed':time.time()-started}),flush=True)
        if arm=='raw':pred['action_prior'],meta['action_prior']=fit_dual(g,gx,tr,te,fold,'prior')
        nm=arm+'_real_next_ceiling'
        pred[nm],meta[nm]=static_ceiling(f['train'],f['dev'],arm,fold)
    g,gx=gram_features(tr['lab_history'],te['lab_history'])
    pred['label_history_action'],meta['label_history_action']=fit_dual(g,gx,tr,te,fold,'full')
    pred['copy_exact']=te['cur'].float()
    torch.save({'predictions':pred,'target':te['y'],'current':te['cur'],'train_fold':fold,'fit':meta,
                'source_id':digest(OUT/'native_ids.json'),'code_sha256':digest(__file__)},OUT/'native_predictions.pt')
    result=report(pred,tr,te,episodes,meta)
    result['source_id']=digest(OUT/'native_ids.json');result['code_sha256']=digest(__file__)
    result['feature_cache_extraction_source_id']=f['source_id']
    result['implementation_correction']='First run stopped at real-next ceiling81tokens vs63maplabels; failed code/IDs/log preserved. Map-only ceiling fixed before any DEV score was seen; frozen feature cache reused unchanged.'
    result['elapsed_seconds']=time.time()-started
    write('native_result.json',result)
    print(json.dumps({'stage':'native_done','elapsed_seconds':result['elapsed_seconds'],
                      'full_ap':{n:{c:result['models'][n][c+'/full']['ap'] for c in ('zombie','cow')} for n in pred}}),flush=True)


if __name__=='__main__':main()
