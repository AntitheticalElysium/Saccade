"""Aggregate fixed marginals, without mislabeling expected counts as P(any)."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
from study import *
from score_cpu import discrimination
from stochastic_access_cpu import ratio_ci

def run():
    torch.set_num_threads(4);data=load(OUT/'stochastic_access_rows.pt');y=data['truth'].double().sum(-2);current=data['current'].any(-2);report={}
    for name,probs in data['probabilities'].items():
        counts={q:p.sum(-2) for q,p in probs.items()};report[name]={}
        for j,kind in enumerate(('zombie','cow','skeleton')):
            report[name][kind]={}
            for q,score in counts.items():
                report[name][kind][q]={}
                for sub,mask in (('all',torch.ones_like(y[...,j],dtype=torch.bool)),('current_type_absent',~current[...,j])):
                    target=y[...,j];e=(score[...,j]-target).square();den=mask.sum(-1);r=discrimination(score[...,j][mask][None],(target>0)[mask][None])
                    r.update(episodes=int(mask.any(-1).sum()),positive_episodes=int((mask&(target>0)).any(-1).sum()),expected_count_MSE=ratio_ci((e*mask).sum(-1),den),
                        mean_pred_count=float(score[...,j][mask].mean()),mean_real_count=float(target[mask].mean()))
                    for baseline in ('anchor','prior','native_bank','native_real'):
                        b=(counts[baseline][...,j]-target).square();r['MSE_minus_'+baseline]=ratio_ci(((e-b)*mask).sum(-1),den)
                    report[name][kind][q][sub]=r
        print(json.dumps(dict(count_scored=name,zombie_absent={q:report[name]['zombie'][q]['current_type_absent'] for q in ('belief','anchor','native_real')})),flush=True)
    write(OUT/'stochastic_counts.json',dict(complete=True,models=report,ranking_score_is_expected_count_not_Pany=True,source_sha256=pins([Path(__file__),HERE/'STOCHASTIC_COUNT_AMENDMENT.md',HERE/'score_cpu.py',HERE/'stochastic_access_cpu.py',OUT/'stochastic_access_rows.pt'])))
    assert not torch.cuda.is_initialized()

if __name__=='__main__':run()
