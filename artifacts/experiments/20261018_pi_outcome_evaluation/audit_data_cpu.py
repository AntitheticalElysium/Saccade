"""Reproducible label/support and mathematical checks for the diagnostic assay."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import collections,json,torch
from common import *
from binary_metrics import checks as binary_checks
from analyse_cpu import statistics_checks

def run():
    torch.set_num_threads(4);t=load(OUT/'train_tape.pt');ledger=[json.loads(s) for s in LEDGER.read_text().splitlines()]
    baselines={};coverage={}
    for split in ('FIT','CAL','AUDIT'):
        indices=[i for i,s in enumerate(t['split']) if s==split];ix=torch.tensor(indices)
        w=t['weight'][ix].double();r=t['reward'][ix].double();a=t['action'][ix]
        baselines[split]=dict(zero_reward_MSE=float((w*r.square()).sum()/w.sum()),zero_reward_MAE=float((w*r.abs()).sum()/w.sum()),
            weighted_nonzero_reward=float((w*(r!=0)).sum()/w.sum()),raw_nonzero_reward=int((r!=0).sum()),
            action_counts=torch.bincount(a,minlength=17).tolist(),sleep_deaths=int(t['dead'][ix][a==6].sum()),sleep_cases=int((a==6).sum()))
        states=collections.defaultdict(set);entries=[]
        for i in indices:
            row=ledger[int(t['row'][i])];key=(row['episode_id'],row['start']+int(t['start'][i])+14)
            states[key].add(int(t['action'][i]));entries.append((i,key))
        sleep=[(i,k) for i,k in entries if int(t['action'][i])==6];den=sum(float(t['weight'][i]) for i,k in sleep)
        coverage[split]=dict(draws=len(ix),unique_physical_transitions=len(states),states_with_multiple_observed_outgoing_actions=sum(len(v)>1 for v in states.values()),
            sleep_draws=len(sleep),unique_sleep_transitions=len({k for i,k in sleep}),sleep_episodes=len({k[0] for i,k in sleep}),
            unique_sleep_death_transitions=len({k for i,k in sleep if bool(t['dead'][i])}),
            importance_weighted_sleep_terminal_rate=sum(float(t['weight'][i])*bool(t['dead'][i]) for i,k in sleep)/den,
            known_source='factual TRAIN only; no matched alternative actions at a fixed physical state; not readiness or sleep-initiation labels')
    source=pins([HERE/'audit_data_cpu.py',HERE/'analyse_cpu.py',HERE/'binary_metrics.py',OUT/'train_tape.pt',LEDGER])
    write(OUT/'label_baselines.json',dict(population='importance-weighted uniform cached windows',summary=baselines,
        metric_checks=binary_checks(),statistics_checks=statistics_checks(),source_sha256=source))
    write(OUT/'coverage.json',dict(summary=coverage,source_sha256=source))
    dev=load(OUT/'dev.pt');reward=load(OUT/'reward_dev.pt');v=dev['visible'];mask=(~v[:,1520].bool())&(v[:,1515]*9>=8.99)
    equality=dict(roots=int(mask.sum()),episodes=len(set(dev['seeds'][mask].tolist())),
        all_P32_sleep_noop_exact=bool(torch.equal(dev['P'][mask,6],dev['P'][mask,0])),
        actual_reward_fork_successors_exact=int((reward['frames'][mask,6]==reward['frames'][mask,0]).flatten(1).all(1).sum()),
        role='posthoc physical alias falsification from visible sleep-ineligibility, not a calibration or selection rule')
    write(OUT/'sleep_alias_data.json',dict(summary=equality,source_sha256=pins([HERE/'audit_data_cpu.py',OUT/'dev.pt',OUT/'reward_dev.pt'])))
    # Describe the evaluation target itself: H1 may be a deterministic
    # consequence test even though later outcomes vary across simulator keys.
    by_horizon={}
    for H in (1,4,8,16):
        p=dev['P'][:,:,H-1].double()
        by_horizon[str(H)]=dict(mean_death=float(p.mean()),
            branches_with_key_disagreement=int(((p>0)&(p<1)).sum()),total_branches=p.numel(),
            sleep_mean_death=float(p[:,6].mean()),noop_mean_death=float(p[:,0].mean()),
            sleep_minus_noop=float((p[:,6]-p[:,0]).mean()),
            uniform_safe=float(1-p.mean()),empirical_label_oracle_safe=float(1-p.amin(1).mean()))
    write(OUT/'dev_label_structure.json',dict(roots=200,episodes=143,by_horizon=by_horizon,
        H1_all32_keys_agree=bool(((dev['P'][:,:,0]==0)|(dev['P'][:,:,0]==1)).all()),
        H1_key0_matches_P32=bool(torch.equal(dev['P'][:,:,0],dev['dead_key0'][:,:,0].to(dev['P'].dtype))),
        role='existing target audit, not proof that the underlying terminal law has no rare randomness; oracle uses finite P32',
        source_sha256=pins([HERE/'audit_data_cpu.py',OUT/'dev.pt'])))
    print(json.dumps(dict(complete=True,binary_checks=binary_checks(),statistics_checks=statistics_checks(),sleep_alias=equality)),flush=True)

if __name__=='__main__':run()
