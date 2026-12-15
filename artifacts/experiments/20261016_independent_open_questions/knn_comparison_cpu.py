"""Paired episode uncertainty for new 5NN versus existing same-panel ridge.
Reuses scores; no repeated fitting, calibration or new evaluation-set access.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import json
from pathlib import Path
import sys
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import knn_cpu as K


def main():
    torch.set_num_threads(2)
    new=torch.load(K.OUT/'knn_scores.pt',map_location='cpu',weights_only=False)
    old=torch.load(K.BASE/'diagnostic_scores.pt',map_location='cpu',weights_only=False)
    assert torch.equal(new['test_labels'],old['labels'])
    assert torch.equal(new['test_episode_index'],old['episode_index'])
    epi=new['test_episode_index'];n=int(epi.max())+1
    picks=torch.randint(n,(500,n),generator=torch.Generator().manual_seed(20261097))
    counts=torch.zeros(500,n,dtype=torch.long)
    counts.scatter_add_(1,picks,torch.ones_like(picks))
    result={'unit':'paired episode seed','bootstrap_draws':500,'inputs':{str(p.relative_to(K.ROOT)):K.sha(p) for p in [Path(__file__),K.OUT/'knn_scores.pt',K.BASE/'diagnostic_scores.pt']},'metrics':{}}
    for i,name in enumerate(('zombie','cow')):
        labels=new['test_labels'][:,i]
        ns=new['test_scores']['deployed'][:,i];oscore=old['scores']['saved'][:,i]
        delta=K.weighted_ap(ns,labels,epi,counts)-K.weighted_ap(oscore,labels,epi,counts)
        delta=delta[~delta.isnan()]
        result['metrics'][name]={'knn':K.rank_metrics(ns,labels),'previous_ridge':K.rank_metrics(oscore,labels),'knn_minus_ridge_ap_ci95':[float(delta.quantile(q))for q in (.025,.975)]}
    (K.OUT/'knn_comparison.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result['metrics'],indent=1))


if __name__=='__main__':main()
