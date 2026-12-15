"""Single-thread CPU checks for S2 proposal / danger review; no model or GPU run.

Toy examples are evaluator falsification checks, not Saccade efficacy experiments.
"""
import os
os.environ.setdefault('JAX_PLATFORMS','cpu')
import hashlib, json, math
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

ROOT=Path(__file__).resolve().parents[3]
HERE=Path(__file__).resolve().parent
FOLLOW=ROOT/'artifacts/experiments/20261107_f4_followups'

def dev_windows():
    z=np.load(ROOT/'artifacts/eda/s0/s0_dev_labels.npz')
    lengths=z['ep_T']; ao=np.r_[0,np.cumsum(lengths)]; so=np.r_[0,np.cumsum(lengths+1)]
    exo,done=z['t_exogenous'],z['t_terminated']
    windows=0; positions=np.zeros(16,int); epochs=set(); health=z['s_body'][:,0]
    term_examples=[]; positive_health_terms=0
    for e,T in enumerate(lengths):
        for t in range(0,int(T)-15,16):
            if not exo[ao[e]+t:ao[e]+t+16].all():continue
            windows+=1;epochs.add(e)
            positions+=done[ao[e]+t:ao[e]+t+16].astype(int)
        for t in np.nonzero(done[ao[e]:ao[e+1]])[0]:
            hp=int(health[so[e]+t+1])
            if hp>0:
                positive_health_terms+=1
                if len(term_examples)<5:term_examples.append(dict(episode=int(e),transition=int(t),health=hp,
                    episode_steps=int(T),terrain_at_player=int(z['s_view'][so[e]+t+1,3,4])))
    return dict(windows=windows,source_episodes=len(epochs),recorded_termination_positions=positions.tolist(),
        terminations_with_positive_health=positive_health_terms,examples=term_examples)

def evaluator_counterexamples():
    # Exact Bayes belief, no observation of the fair hidden bit. Privileged
    # state-action values differ, but the best attainable history-conditioned
    # value is 0.5 for either action. A >random state-ranking gate would fail it.
    hidden_q=np.array([[1.,0.],[0.,1.]])
    belief_q=np.full((2,2),.5)
    chosen=belief_q.argmax(1)
    po={'hidden_state_Q':hidden_q.tolist(),'exact_belief_Q':belief_q.tolist(),
        'ranking_accuracy_vs_privileged_oracle':float((chosen==hidden_q.argmax(1)).mean()),
        'policy_value':float(hidden_q[np.arange(2),chosen].mean()),'optimal_observation_policy_value':.5}
    # A perfect stochastic model and independent simulator both have a Bernoulli(.1)
    # rewarding action versus a deterministic .05 action. With 4 and 8 draws,
    # either empirical Q gap is positive iff it sees at least one rewarding draw.
    p_model,p_oracle=1-.9**4,1-.9**8
    mc={'rewarding_action_true_mean':.1,'safe_action_mean':.05,'model_draws':4,'oracle_draws':8,
        'perfect_model_vs_oracle_rank_agreement':p_model*p_oracle+(1-p_model)*(1-p_oracle),
        'oracle8_vs_independent_oracle8_agreement':p_oracle**2+(1-p_oracle)**2,
        'no_rare_event_model4':.9**4,'no_rare_event_oracle8':.9**8}
    # Weight by the absolute simulator-estimated action gap, as proposed in L3.
    hist=np.arange(9)
    prob=np.array([math.comb(8,int(n))*.1**n*.9**(8-n) for n in hist])
    weight=abs(hist/8-.05)
    mc['oracle_gap_weighted_perfect_model_vs_oracle_agreement']=float(
        (prob*weight*np.where(hist>0,p_model,1-p_model)).sum()/(prob*weight).sum())
    # Independent correct trajectories after a stochastic branch need not have
    # the same state. Their own next reward equals their own state. Filtering
    # the simulator by the MODEL's state yields a wrong comparison.
    return dict(partial_observability=po,finite_sampling=mc,diverged_trajectory={
        'model_reward_given_model_state0':0.,'simulator_reward_given_simulator_state0':0.,
        'simulator_reward_given_independent_model_state0':.5})

def danger():
    p=FOLLOW/'readings/danger'
    f4=json.loads((p/'c1_f4.json').read_text());f3=json.loads((p/'c2_f3.json').read_text())
    timers={s:{w:{k:r[s]['change'][k]['est'] for k in ('gen','true','gen_over_true')}
               for w,r in [('F4',f4['strata']),('F3',f3['strata'])]} for s in f4['strata']}
    d=json.loads((p/'d1_d2.json').read_text()); ex=d['exposure_per_pass (train labels: ready zombie hits by state and starting health)']
    correlations={}
    for world,q in d['success'].items():
        correlations[world]={}
        for state in ('awake','asleep'):
            keys=[k for k in q['cells'] if k.startswith(state+'_')]
            val=spearmanr([ex[k] for k in keys],[q['cells'][k]['drawn_drop'] for k in keys])
            correlations[world][state]=dict(cells=len(keys),rho=float(val.statistic),p_descriptive=float(val.pvalue))
    a=np.load(ROOT/'artifacts/experiments/20261106_p1f4/readings/consequences/curves/raw.npz')
    b=np.load(ROOT/'artifacts/experiments/20261106_determinant_curves/readings/raw.npz')
    assert np.array_equal(a['zombie/j'],b['zombie/j'])
    return dict(timers=timers,stratified_exposure_correlations=correlations,
        F3_F4_zombie_curve_rows_identical=True,
        caveat='C2 health strata use a different capped RNG sample than F4 M1; timer strata match by construction. '
               'Exposure correlations condition on recorded hits and have only nine cells per sleep state.')

def main():
    result=dict(dev_windows=dev_windows(),evaluator_counterexamples=evaluator_counterexamples(),danger=danger())
    files=[ROOT/'saccade/design/S2_PROPOSAL.md',ROOT/'saccade/design/TEST_SPEC.md',FOLLOW/'RESULTS.md',
        FOLLOW/'danger_checks.py',FOLLOW/'danger_m.py',FOLLOW/'readings/danger/c1_f4.json',
        FOLLOW/'readings/danger/c2_f3.json',FOLLOW/'readings/danger/c3_f4.json',FOLLOW/'readings/danger/c3_f3.json']
    result['input_sha256']={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    (HERE/'CHECKS.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__':main()
