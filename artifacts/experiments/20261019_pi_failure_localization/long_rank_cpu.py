"""Paired episode rank contrasts for true versus synthetic older history."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
from study import *
from rank_intervals_cpu import weighted

def prepare(score,target,mask):
    s=np.asarray(score)[mask];y=np.asarray(target)[mask].astype(np.int64);roots=np.repeat(np.arange(200),16).reshape(200,16)[mask]
    order=np.argsort(-s,kind='stable');s=s[order];y=y[order];roots=roots[order]
    return y,roots,np.r_[np.flatnonzero(np.diff(s)!=0),len(s)-1]

def run():
    j=json.loads((OUT/'long_scores.json').read_text());assert j['complete'];data=load(OUT/'long_score_rows.pt');phase=load(OUT/'long_phase_rows.pt')['rows']
    gen=np.random.default_rng(2026101901);draw=gen.integers(200,size=(4000,200));weights=np.stack([np.bincount(a,minlength=200) for a in draw]);report={}
    for name,routes in data['delta'].items():
        report[name]={}
        for i,nm in ((1,'food'),(2,'drink')):
            y=data['truth_delta'].numpy()[...,i]<=-.5;ph=phase[nm]
            masks=dict(all=np.ones((200,16),bool),ordinary_newly_identified=(ph['ordinary']&ph['long']&~ph['short']).numpy(),ordinary_still_ambiguous=(ph['ordinary']&~ph['long']).numpy())
            report[name][nm]={}
            for cohort,mask in masks.items():
                preds={q:prepare(-d.numpy()[...,i],y,mask) for q,d in routes.items()};values={q:np.stack([weighted(v,w) for w in weights]) for q,v in preds.items()}
                row=dict(transitions=int(mask.sum()),positives=int(y[mask].sum()),episodes=int(mask.any(-1).sum()),contrasts={})
                for control in ('short','repeat_prefix'):
                    dd=values['long']-values[control];qq=np.nanquantile(dd,[.025,.975],axis=0);point=weighted(preds['long'],np.ones(200))-weighted(preds[control],np.ones(200))
                    row['contrasts'][control]={k:dict(difference=float(point[c]),low=float(qq[0,c]),high=float(qq[1,c]),valid_bootstraps=int(np.isfinite(dd[:,c]).sum())) for c,k in enumerate(('AUROC','AP'))}
                report[name][nm][cohort]=row
        print(json.dumps(dict(long_rank=name,drink=report[name]['drink']['all']['contrasts'])),flush=True)
    write(OUT/'long_rank_intervals.json',dict(complete=True,models=report,source_sha256=pins([Path(__file__),HERE/'rank_intervals_cpu.py',OUT/'long_scores.json',OUT/'long_score_rows.pt',OUT/'long_phase_rows.pt'])))
    assert not torch.cuda.is_initialized()

if __name__=='__main__':run()
