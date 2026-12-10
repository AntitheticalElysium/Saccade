"""Descriptive failure attribution; never changes the declared choice rule."""
import json
import numpy as np
import torch
from common import ROOT,HERE,OUT,NAMES,load,sha,write,choices,cluster_ci


def check_statistics():
    r=np.zeros((3,17));b=np.array([6,2,0]);r[1,1]=-1;r[2,1:3]=-1
    p=choices(r,b)
    assert p[0,6]==1 and p[1,1]==1 and p[2,1]==p[2,2]==.5
    assert np.array_equal(p.sum(1),np.ones(3))
    # Unequal cluster sizes: retain the root-weighted estimand on every draw.
    d=np.array([1.,1.,-1.]);s=np.array([1,1,2]);got=cluster_ci(d,s,draws=4000)
    g=np.random.default_rng(2026101801);draw=g.integers(2,size=(4000,2))
    expected=np.array([np.concatenate([d[s==j+1] for j in z]).mean() for z in draw])
    assert got['mean']==d.mean()
    assert got['low']==np.quantile(expected,.025) and got['high']==np.quantile(expected,.975)
    return dict(choice_ties=True,strict_override=True,unequal_episode_size_bootstrap=True)


def describe(risk,roots):
    bc=roots['bc'].numpy();P=roots['Pfull'].numpy()[:,:,15];s=roots['seeds'].numpy()
    pr=choices(risk,bc);base=1-P[np.arange(len(bc)),bc];v=1-(pr*P).sum(1);delta=v-base
    contrib=pr*(1-P-base[:,None])
    masks={'all':np.ones(len(bc),bool),'BC_is_sleep':bc==6,'BC_is_not_sleep':bc!=6,
        'sleep_hazard_ge_0.25_vs_best_move':P[:,6]-P[:,:5].min(1)>=.25,
        'sleep_hazard_lt_0.25_vs_best_move':P[:,6]-P[:,:5].min(1)<.25}
    strata={}
    for name,m in masks.items():
        if not m.any():continue
        strata[name]=dict(roots=int(m.sum()),episodes=int(len(set(s[m]))),
            expected_safe=float(v[m].mean()),BC_expected_safe=float(base[m].mean()),
            difference_vs_BC=cluster_ci(delta[m],s[m]),sleep_selected=float(pr[m,6].mean()))
    return dict(action_selection=pr.mean(0).tolist(),
        survival_delta_contribution_by_selected_action=contrib.mean(0).tolist(),
        sleep_contribution=float(contrib[:,6].mean()),
        non_sleep_contribution=float(np.delete(contrib,6,1).sum(1).mean()),
        strata=strata,causal_claim=False,
        warning='Outcome-defined strata are explanatory on opened DEV, not a fitted policy or a confirmatory subgroup result.')


def lineage():
    evidence=ROOT/'artifacts/eda/encoder_recipe_audit_v1/historical_lineage.json'
    old=json.loads(evidence.read_text());checked={}
    for name,row in old['checkpoints'].items():
        p=ROOT/row['path'];actual=sha(p)
        assert actual==row['sha256'],f'checkpoint drift: {p}'
        checked[name]=dict(path=row['path'],sha256=actual)
    adaptations={}
    for name in NAMES[1:]:
        kind='ic' if name.startswith('ic') else 'pi';seed=name[-1]
        d=ROOT/f'artifacts/eda/oracle_v1/transport/{kind}_seed{seed}'
        contract=json.loads((d/'contract.json').read_text());training=json.loads((d/'training.json').read_text())
        parent='artifacts/eda/oracle_v1/paired_event/training/paired_u0000.pt'
        assert contract['sources_inputs'][parent]==checked['D_DV16_wrapper']['sha256']
        assert training['completed'] and training['update']==3000
        history=training['history']
        adaptations[name]=dict(parent_sha256=contract['sources_inputs'][parent],
            contract_sha256=sha(d/'contract.json'),training_sha256=sha(d/'training.json'),
            updates=3000,seeds=contract['seeds'],data_contract_id=contract['data_contract_id'],
            curve_first=history[0],curve_last=history[-1])
    return dict(prior_evidence=str(evidence.relative_to(ROOT)),prior_evidence_sha256=sha(evidence),
        live_checkpoint_hashes_match=True,checkpoints=checked,adaptations=adaptations,
        D_stages=old['D_stages'],D_cumulative_updates=old['D_cumulative_updates'],
        D_teacher_target_occurrences=old['D_teacher_target_occurrences'],
        note='IC and PI independently inherit the same trained seed7 D parent; seed sets are adaptation seeds, not independent scratch ancestry.')


def run():
    torch.set_num_threads(2);roots=load(OUT/'roots.pt');res={}
    P=roots['Pfull'].numpy()[:,:,15];bc=roots['bc'].numpy()
    baselines=dict(BC=float((1-P[np.arange(len(bc)),bc]).mean()),uniform=float((1-P).mean()),
        always_sleep=float((1-P[:,6]).mean()),oracle_empirical=float((1-P.min(1)).mean()),
        BC_empirically_optimal_fraction=float((P[np.arange(len(bc)),bc]==P.min(1)).mean()))
    for name in NAMES:
        for kind in ('HD','HL'):
            p=OUT/f'{name}_{kind}_reused.pt';res[f'{name}_{kind}']=describe(load(p)['risk'],roots)
        p=OUT/f'reader_{name}.pt'
        if p.exists():res[f'{name}_reader']=describe(load(p)['risk'],roots)
    for seed in (1,2):
        p=OUT/f'pi_enter_s{seed}.pt'
        if p.exists():
            z=load(p)
            for kind,v in z['risks'].items():res[f'pi_enter_s{seed}_{kind}']=describe(v['risk'],roots)
    write(OUT/'diagnostics.json',dict(baselines=baselines,statistics_checks=check_statistics(),results=res,
        script_sha256=sha(HERE/'diagnostics_cpu.py')))
    write(OUT/'lineage_verified.json',lineage())
    print(json.dumps(dict(baselines=baselines,arms=len(res),statistics_checks='passed')))


if __name__=='__main__':run()
