"""Exact finite enumeration of candidate forecast scores. Mathematical checks, not a learned Saccade repair."""
import json
from pathlib import Path
import numpy as np
import torch

HERE=Path(__file__).resolve().parent


def main():
    p=.2;theta=np.linspace(0,1,1001);one=[];plug=[];fair=[]
    for t in theta:
        sums=np.zeros(3)
        for y in (0,1):
            for a in (0,1):
                for b in (0,1):
                    mass=(p if y else 1-p)*(t if a else 1-t)*(t if b else 1-t)
                    sums+=mass*np.array([(a-y)**2,((a+b)/2-y)**2,(a-y)*(b-y)])
        one.append(sums[0]);plug.append(sums[1]);fair.append(sums[2])
    fair=np.array(fair);expected=(theta-p)**2+p*(1-p)
    assert np.max(abs(fair-expected))<1e-12
    # Multicategory quadratic score of the marginal: independent soft probability vectors, not sampled labels.
    q1=torch.tensor([.1,.7,.2],dtype=torch.float64,requires_grad=True)
    q2=torch.tensor([.3,.4,.3],dtype=torch.float64,requires_grad=True);target=2
    loss=q1@q2-q1[target]-q2[target]
    g1,g2=torch.autograd.grad(loss,(q1,q2))
    eye=torch.eye(3,dtype=torch.float64)[target]
    assert torch.allclose(g1,q2.detach()-eye) and torch.allclose(g2,q1.detach()-eye)
    out={'scope':'Exact score identity and differentiability of probability readouts; no learner, physical-scene or actor improvement established.',
         'truth_probability':p,'optimal_forecast_probability':{'one_sample_squared_error':float(theta[np.argmin(one)]),
             'two_sample_mean_squared_error':float(theta[np.argmin(plug)]),'two_sample_fair_score':float(theta[np.argmin(fair)])},
         'fair_identity_max_error':float(np.max(abs(fair-expected))),
         'multicategory_readout_gradients':{'first':g1.tolist(),'second':g2.tolist()}}
    (HERE/'forecast_score_checks.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out,indent=2))


if __name__=='__main__':main()
