"""INIT_PLAN.md: native full-model sampler schedules, no target-fed generation or training."""
import os
os.environ.setdefault('JAX_PLATFORMS','cpu')
import copy,importlib,json,time
from pathlib import Path
import numpy as np
import torch
from saccade import model as M,train as TR
from saccade.eval import s1 as S

T=importlib.import_module('artifacts.experiments.20261101_regression_localization.trace')
F=importlib.import_module('artifacts.experiments.20261101_regression_localization.field')
A=importlib.import_module('artifacts.experiments.20261101_regression_localization.analyze')
HERE=Path(__file__).resolve().parent
DEV=torch.device('cuda')
ALGS={'production':(5,3,1),'max5_e32_c0':(5,32,0),'max20_e32_c0':(20,32,0),'max20_e8_c0':(20,8,0)}


def main():
    torch.set_num_threads(4);out=HERE/'initialization';out.mkdir(exist_ok=True)
    base=json.loads((HERE/'timeline/contexts.json').read_text());controls=json.loads((HERE/'field/contexts.json').read_text())
    classes={c:[tuple(r) for r in rows] for c,rows in {**controls,**{c:base[c] for c in ('random','risky')}}.items()}
    L=S.first_episodes(dict(np.load(S.LABELS/'s0_dev_labels.npz')),200)
    model,cfg=T.AI.load(T.WORLDS['beta']/'ckpt_10.pt');model.requires_grad_(False)
    rules={int(k):tuple(v) for k,v in json.loads((T.PM.HERE/'map.json').read_text())['rule'].items()}
    enc=S.encode(model,L,cfg,windows=T.PM.window_of_state(L,rules))
    fit=json.loads((HERE/'field/summary.json').read_text())['models']['beta']['reader']
    w=torch.tensor(fit['weights'],dtype=torch.float32,device=DEV);b=fit['bias']
    path=T.WORLDS['beta']/'ckpt_10.pt';reader=S.load_reader(T.WORLDS['beta']/'s1/results.reader.pt',path,DEV)
    score=lambda parts:(F.features(parts)@w+b).float().cpu().numpy()
    def kinds(parts):
        p,v=parts[0],parts[2]
        with TR.autocast(DEV,cfg):
            x=torch.cat([p[:,:63].reshape(-1,p.shape[-1]),v.repeat_interleave(63,0)],-1)
            k=reader(x)['kind'].argmax(-1).reshape(len(p),63).cpu().numpy()[:,S.KEEP[:63]]
        return {n:(k==j).sum(1) for j,n in enumerate(('zombies','cows','skeletons','arrows'),1)}
    osample,odenoised=M.sample,M.denoised
    captures=[];first=[];active=[False]
    def den(*args,**kw):
        z=odenoised(*args,**kw)
        if active[0] and not first:first.append(score(tuple(p[:,0] for p in z[0])))
        return z
    def sample(*args,**kw):
        first.clear();active[0]=True
        try:z=osample(*args,**kw)
        finally:active[0]=False
        parts=tuple(p[:,0] for p in z)
        captures.append({'awake':score(parts),'first_awake':first[0],**kinds(parts)})
        return z
    M.denoised=den
    # Hooks must not change the native output on a real, nonzero trained model.
    T.CLASSES=('wake9',);small={'wake9':classes['wake9'][:8]}
    q,_=T.evaluate(model,cfg,enc,L,small,2)
    M.sample=sample;captures.clear();r,_=T.evaluate(model,cfg,enc,L,small,2)
    parity=max(float(np.max(abs(q['wake9'][k]-r['wake9'][k]))) for k in q['wake9'] if k.startswith('gen_'))
    assert parity<1e-5,parity
    result={'plan_sha256':TR.file_sha256(HERE/'INIT_PLAN.md'),'hook_parity_max':parity,'algorithms':{},'draws':4}
    for name,(smax,steps,churn) in ALGS.items():
        c=copy.deepcopy(cfg);c['edm']['sampler'].update(sigma_max=smax,steps=steps,s_churn=churn)
        raw={};start=time.time()
        for cl,rows in classes.items():
            T.CLASSES=(cl,);captures.clear()
            z,_=T.evaluate(model,c,enc,L,{cl:rows},4);x=z[cl]
            for key in captures[0]:x['gen_'+key]=np.concatenate([t[key] for t in captures])
            # Frozen-reader real-reference counts on the SAME histories, no generated-reader shortcut.
            p=torch.stack([enc[e]['p'][t] for e,t in rows]).float().to(DEV)
            v=torch.stack([enc[e]['v'][t] for e,t in rows]).float().to(DEV)
            rr=kinds((p,None,v))
            for key,vals in rr.items():x['real_'+key]=np.repeat(vals,4)
            raw[cl]=x
        p=out/f'{name}.npz'
        np.savez_compressed(p,**{f'{cl}__{k}':v for cl,z in raw.items() for k,v in z.items() if not k.endswith('features')})
        rr=A.read(p,4)
        stats={cl:{k:T.AI.G.estimate(v,np.ones(len(v),bool),z['ep']) for k,v in z.items()
                   if k.startswith(('real_','gen_','truth_'))} for cl,z in rr.items()}
        result['algorithms'][name]={'settings':(smax,steps,churn),'seconds':time.time()-start,'classes':stats}
        print(name,'seconds',round(time.time()-start,1),flush=True)
        for cl,z in stats.items():print(cl,{k:round(z[k]['est'],4) for k in ('truth_reward','gen_reward_pos','gen_awake','gen_first_awake','gen_reward_brier_fair')},flush=True)
        (out/'summary.json').write_text(json.dumps(result,indent=1))
    M.sample,M.denoised=osample,odenoised
    print('DONE',out,flush=True)


if __name__=='__main__':main()
