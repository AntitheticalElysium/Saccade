"""Post hoc frozen controls; no world optimization or checkpoint changes."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['OPENBLAS_NUM_THREADS']='1'
import json
import numpy as np
import torch
from common import HERE, SEEDS, ARMS, Predictor, posterior, oracle_forecasts, ALPHA, BETA, sha, json_write
from evaluate import infer, probe, losses


def invert(c):
    s,p=np.linalg.solve(np.array([[c[1],-c[0]],[c[2],-c[1]]]),c[2:4])
    roots=np.sort(np.roots([1,-s,p]))
    weights=np.linalg.solve(np.array([roots,roots**2]),c[:2])
    return dict(q=roots.tolist(),alpha=((1-roots)/2).tolist(),
                beta=((1-np.sqrt(weights/.5))/2).tolist())


def main():
    torch.set_num_threads(2)
    assert json.loads((HERE/'results.json').read_text())['complete']
    train=np.load(HERE/'data/train_observed.npy')
    audit=np.load(HERE/'data/train_audit.npz')
    test=np.load(HERE/'data/test_observed.npy')
    truth=np.load(HERE/'data/test_audit.npz')
    fit=train[:8192]
    fy=np.stack((audit['state'][:8192,63],audit['regime'][:8192]),axis=1)
    ty=np.stack((truth['state'][:,63],truth['regime']),axis=1)
    report=dict(post_hoc=True,random_initializations={},functional_queries={},moments={})
    for seed in SEEDS:
        torch.manual_seed(seed);model=Predictor().eval()
        h,p,_=infer(model,test,'multi64')
        fh,_,_=infer(model,fit,'multi64')
        reader,_=probe(fh,h,fy,ty)
        report['random_initializations'][str(seed)]=dict(reader=reader,
            native_H1_Brier=float(losses(p[:,0],test[:,64])['Brier'].mean()))
    # Same observed prefixes and endpoint, different intervening evidence.
    surprise=train[:512,:64].copy();sustained=surprise.copy()
    surprise[:,60:64]=np.array([0,0,0,1]);sustained[:,60:64]=1
    oracle_a=oracle_forecasts(posterior(surprise))[:,0]
    oracle_b=oracle_forecasts(posterior(sustained))[:,0]
    report['functional_queries']['oracle']=dict(mean_surprise=float(oracle_a.mean()),
        mean_sustained=float(oracle_b.mean()),mean_gap=float((oracle_b-oracle_a).mean()))
    for seed in SEEDS:
        for arm in ARMS:
            model=Predictor();ckpt=torch.load(HERE/'runs'/f'{arm}_seed{seed}'/'step4000.pt',
                map_location='cpu',weights_only=False);model.load_state_dict(ckpt['model']);model.eval()
            _,a,_=infer(model,surprise,arm);_,b,_=infer(model,sustained,arm)
            report['functional_queries'][f'{arm}_seed{seed}']=dict(mean_surprise=float(a[:,0].mean()),
                mean_sustained=float(b[:,0].mean()),mean_gap=float((b[:,0]-a[:,0]).mean()),
                gap_MSE_vs_oracle=float((((b[:,0]-a[:,0])-(oracle_b-oracle_a))**2).mean()))
    transition=np.zeros((4,4))
    emission=[]
    for r in range(2):
        a=ALPHA[r];transition[2*r:2*r+2,2*r:2*r+2]=[[1-a,a],[a,1-a]]
        emission.extend([-(1-2*BETA[r]),1-2*BETA[r]])
    emission=np.array(emission)
    c=np.array([np.full(4,.25)@np.diag(emission)@np.linalg.matrix_power(transition,k)@emission
                for k in range(1,5)])
    formula=np.array([(.5*(1-2*BETA)**2*(1-2*ALPHA)**k).sum() for k in range(1,5)])
    assert np.max(np.abs(c-formula))<1e-12
    exact=invert(c)
    assert np.max(np.abs(np.array(exact['alpha'])-ALPHA))<1e-10
    assert np.max(np.abs(np.array(exact['beta'])-BETA))<1e-10
    signed=train.astype(np.float64)*2-1
    empirical=np.array([(signed[:,:-k]*signed[:,k:]).mean() for k in range(1,5)])
    report['moments']=dict(exact_C=c.tolist(),exact_recovery=exact,
        matrix_formula_maxabs=float(np.abs(c-formula).max()),
        TRAIN_C=empirical.tolist(),TRAIN_estimate=invert(empirical),
        true_alpha=ALPHA.tolist(),true_beta=BETA.tolist(),
        interpretation='population identification verified; finite TRAIN moment inversion inaccurate')
    report['source_sha256']={p:sha(HERE/p) for p in ['SUPPLEMENT_NOTE.md','PROOF_EXTENSION.md','supplemental_controls.py']}
    json_write(HERE/'supplemental_results.json',report)
    print(json.dumps(report),flush=True)


if __name__=='__main__':main()
