"""Reproduce the component benchmark originally executed inline; no fitting."""
import importlib.util,json,time,statistics,torch
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]

def run():
    torch.set_num_threads(2)
    p=ROOT/'artifacts/experiments/20261019_d4mj_objective_design/objective_functions.py'
    spec=importlib.util.spec_from_file_location('objective_components',p)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    x=torch.load(HERE/'reference_statistics.pt',map_location='cpu',weights_only=False,mmap=True)
    cr=m.error_second_moment(x['predref'],x['target'])
    c0=m.error_second_moment(x['pred0'],x['target'])
    cc=m.error_second_moment(x['copy'],x['target'])
    cut=torch.linalg.eigvalsh(c0-cr)[:,-1]*.01
    W,mask,_=m.predictive_skill_whitener(c0,cr,cut)
    seconds=[]
    for _ in range(5):
        began=time.perf_counter();q,_,risk=m.choose_regret_direction(cc,cr,W,mask)
        seconds.append(time.perf_counter()-began)
    result=dict(scope='Actual CPU component; .01 relative floor is timing only, not statistical qualification',
        median_seconds=statistics.median(seconds),all_seconds=seconds,selected_group=q,
        regret=risk,positive_dimensions=mask.sum(-1).tolist())
    # Preserve the original inline measurement in prototype_timing.json.
    (HERE/'prototype_timing_reproduction.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))

if __name__=='__main__':run()
