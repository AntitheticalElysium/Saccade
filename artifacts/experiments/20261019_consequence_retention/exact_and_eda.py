"""New exact countercheck and bounded read-only join of previously opened DEV data."""
import itertools, json, math
from pathlib import Path
import numpy as np
import torch
from study import HERE, sha, write
ROOT=HERE.parents[2]

def h(p):
    p=np.asarray(p,dtype=float)
    return -(p*np.log(np.clip(p,1e-30,1))+(1-p)*np.log(np.clip(1-p,1e-30,1)))

def exact():
    states=np.array(list(itertools.product((0,1),repeat=3)))
    weights=np.where(states[:,0]==1,.1,.9)*.25;rows=[]
    for code in itertools.product((0,1),repeat=8):
        code=np.array(code);obs=0.;out=0.;acc=0.
        for z in (0,1):
            sel=code==z;mass=weights[sel].sum()
            if not mass:continue
            probs=(weights[sel,None]*states[sel]).sum(0)/mass
            obs+=mass*h(probs[1:]).sum();out+=mass*float(h(.1+.8*probs[0]))
            acc+=mass*max(probs[0],1-probs[0])
        rows.append(dict(code=code.tolist(),observation_risk=float(obs),outcome_risk=float(out),
                         sum_risk=float(obs+out),decision_accuracy=float(acc)))
    best=min(r['sum_risk'] for r in rows);opt=[r for r in rows if abs(r['sum_risk']-best)<1e-10]
    feasible=[r for r in rows if r['outcome_risk']<=float(h(.1))+.01]
    assert len(opt)>0 and all(abs(r['decision_accuracy']-.9)<1e-9 for r in opt)
    assert len(feasible)==2 and all(abs(r['decision_accuracy']-1)<1e-9 for r in feasible)
    out=dict(codes=256,optimum_sum=best,optimal_codes=opt,feasible_at_population_tolerance=feasible,
             bayes_outcome_entropy=float(h(.1)),risk_if_S_discarded=float(h(.18)),
             wrong_choice_KL_floor=math.log(2)-float(h(.1)),
             regret_bound_coefficient=.8/(math.log(2)-float(h(.1))))
    write(HERE/'exact_results.json',out);print(json.dumps(out))

def eda():
    path=ROOT/'artifacts/eda/pi_outcome_evaluation_v1/reward_dev.pt'
    data=torch.load(path,map_location='cpu',weights_only=False,mmap=True)
    r=data['reward'];dead=data['terminated'];health=data['health_delta'];ach=data['achievement_delta']
    assert torch.allclose(r,ach+.1*health,atol=1e-6,rtol=0)
    same=((r-r[:,:1]).abs().amax(1)<1e-6)&(dead==dead[:,:1]).all(1)
    images=data['frames'];different=(images!=images[:,:1]).flatten(1).any(1)
    noop=images[:,0:1]
    # A visual distinction is not necessarily a consequential distinction.
    row=dict(roots=len(r),episodes=143,actions_per_root=r.shape[1],single_branch_per_action=True,
        source_sha256={str(path.relative_to(ROOT)):sha(path)},reward_formula_max_error=float((r-ach-.1*health).abs().max()),
        nonzero_reward_branches=int((r.abs()>1e-6).sum()),terminated_branches=int(dead.sum()),
        roots_action_varying_reward=int((~((r-r[:,:1]).abs().amax(1)<1e-6)).sum()),
        roots_action_varying_terminal=int((~(dead==dead[:,:1]).all(1)).sum()),
        roots_all_actions_same_reward_and_continuation=int(same.sum()),
        those_with_different_successor_pixels=int((same&different).sum()),
        caveat='Same one-step outcome labels do not establish equivalence of future dynamics; no new Craftax labels or fits.')
    old=ROOT/'artifacts/eda/pi_outcome_evaluation_v1/dev_label_structure.json'
    audit=json.loads(old.read_text());row['existing_delayed_terminal_audit']=audit['by_horizon']
    row['source_sha256'][str(old.relative_to(ROOT))]=sha(old)
    write(HERE/'existing_data_eda.json',row)
    print(json.dumps({k:v for k,v in row.items() if k not in ('source_sha256','existing_delayed_terminal_audit')}))

if __name__=='__main__':exact();eda()
