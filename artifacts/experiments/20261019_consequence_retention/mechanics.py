"""Privileged feasibility unit test and exact rarity sensitivity, never learner evidence."""
import math,json
import numpy as np
import torch
from study import HERE,load,write
from study_v3 import Model,scores

def run():
    torch.set_num_threads(2);m=Model();m.eval()
    # Explicit cue-addressing assignment, for checking representability/scoring only.
    # It is not fitted, not used for initialization, calibration or model selection.
    with torch.no_grad():
        for p in m.parameters():p.zero_()
        m.frame[0].weight[0,0]=5;m.frame[0].weight[1,1]=5
        m.attention.weight[0,0]=10
        m.code.weight[0,1]=-10;m.code.weight[1,1]=10
        m.outcome.copy_(torch.tensor([[math.log(9),-math.log(9)],[-math.log(9),math.log(9)]]))
    dev=load('dev');gold=np.load(HERE/'data/dev_audit.npz')['s'];pred=scores(m,dev,'cpu')
    state=pred['state_probability'];q=pred['outcome_by_state_action']
    correct=np.array([np.argmax(q[z]) for z in (0,1)])
    accuracy=(state*(correct[None,:]==gold[:,None])).sum(1).mean()
    assert accuracy>.99999
    # A fresh unplanted network has nonzero encoder gradients under the actual registered objective.
    torch.manual_seed(11);g=Model();x=torch.tensor(dev['x'][:256],dtype=torch.float32)
    a=torch.tensor(dev['action'][:256]);y=torch.tensor(dev['outcome'][:256])
    p=g(x);ll=torch.nn.functional.binary_cross_entropy_with_logits(g.outcome[:,a].T,y[:,None].expand(-1,2),reduction='none')
    (p*ll.detach()).sum(1).mean().backward()
    grad=float(sum(v.grad.square().sum() for n,v in g.named_parameters() if v.grad is not None and not n.startswith(('outcome','observation'))).sqrt())
    assert grad>0
    h=lambda p:-p*math.log(p)-(1-p)*math.log1p(-p)
    rare=[dict(rare_state_probability=p,excess_logloss_if_completely_forgotten=h(.1+.8*p)-h(.1),
               permitted_by_point01_tolerance=h(.1+.8*p)-h(.1)<=.01,
               wrong_rare_state_fraction=1.,mean_regret=.8*p) for p in (.1,.01,.001,.0001)]
    write(HERE/'mechanics.json',dict(privileged_control_not_learned=True,
       planted_one_bit_network_dev_action_accuracy=float(accuracy),
       planted_network_dev_native_logloss=pred['fork_risk_by_action'].tolist(),
       fresh_encoder_gradient_norm=grad,rarity_sensitivity=rare))
    print(json.dumps(dict(planted_accuracy=float(accuracy),fresh_encoder_gradient_norm=grad,rarity_sensitivity=rare)))

if __name__=='__main__':run()
