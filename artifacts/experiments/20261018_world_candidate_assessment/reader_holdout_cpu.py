"""Restore the pre-existing reader TEST split without fitting anything."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import json,torch
from shared import ROOT,HERE,OUT,BASE,ALL,load,write,pins,ci

def run():
    torch.set_num_threads(2);t=load(OUT/'targets.pt');z=load(OUT/'score_per_root.pt')
    source=BASE/'learned_innovation/eval_u3000_h01/analysis_contract.json';old=json.loads(source.read_text())
    ids=[r['episode_id'] for r in t['roots']];testset=set(old['TEST']);fitset=set(old['FIT']);devset=set(old['DEV'])
    assert len(testset)==50 and len(fitset)==100 and len(devset)==50
    assert not testset&(fitset|devset) and set(ids)==testset|fitset|devset
    test=torch.tensor([s in testset for s in ids]);masks=dict(reader_TEST50=test,reader_TEST50_bright=test&t['bright'],
        reader_TEST50_root_mob_present=test&t['mob'][:,0].any((-1,-2)))
    keys=['real_mob_sequence_ES_H16','bank_mob_sequence_ES_H16','real_mob_frame_ES_mean','bank_mob_frame_ES_mean',
        'health_mean_path_MAE','health_drop_Brier_H16','real_zombie_adj_Brier_H16','bank_zombie_adj_Brier_H16']
    summary={name:{cohort:{k:ci(v[k],mask) for k in keys} for cohort,mask in masks.items()}
        for name,v in z['values'].items() if name.startswith('recursive/')}
    pairs=[(f'recursive/pi_enter_s{s}',f'recursive/pi_s{s}') for s in (1,2)]
    pairs += [(f'recursive/pi_s{s}',f'recursive/ic_s{s}') for s in (1,2)]
    pairs += [(f'recursive/pi_enter_s{s}','recursive/D_parent_ref') for s in (1,2)]
    comparisons={a+' minus '+b:{cohort:{k:ci(z['values'][a][k]-z['values'][b][k],mask) for k in keys}
        for cohort,mask in masks.items()} for a,b in pairs}
    write(OUT/'reader_holdout_scores.json',dict(reader_provenance='Real mob reader fits100 of these world-held-out DEV episodes, tunes on50 and reserves50; bank readers use a separate diagnosis TRAIN-seed pool.',
        test_episode_ids=sorted(testset),cohort_counts={k:int(v.sum()) for k,v in masks.items()},summary=summary,paired_comparisons=comparisons,
        interpretation='This is a posthoc provenance sensitivity using the pre-existing fixed reader TEST fold, with no fitting or selection. Primary all200 results are exploratory and not all reader-held-out.',
        source_sha256=pins([source,HERE/'reader_holdout_cpu.py',OUT/'targets.pt',OUT/'score_per_root.pt',
            ROOT/'artifacts/experiments/20261012_oracle/innovation_analysis.py',ROOT/'artifacts/experiments/20260927_levers/scoreboard.py'])))
    print(json.dumps({name:v['reader_TEST50'] for name,v in comparisons.items()}),flush=True)

if __name__=='__main__':run()
