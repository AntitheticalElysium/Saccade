"""One FIT-selected sparse-history check; no new fits or changed gate."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
from common import *
DEST=OUT/'gate_diagnosis_02'
def run():
    settings();d=load(OUT/'targets.pt');c=load(OUT/'reference/calibration.pt');roots=d['roots'];V=c['V'];keep=[1,3,4]
    def differences(mask):
        rr=torch.where(mask)[0];y=d['y'][rr].float();p=c['pred_full'][rr].float();q=c['pred_latest'][rr].float()
        diff=(((q-y).square()-(p-y).square())/V).mean(1)[:,keep].flatten(1)
        groups={}
        for i,j in enumerate(rr.tolist()):groups.setdefault(roots[j]['episode_id'],[]).append(i)
        return torch.stack([diff[ix].mean(0) for ix in groups.values()])
    fit=differences(c['fit']);cal=differences(c['cal']);gain=fit.mean(0)
    count=int(.1*gain.numel());selected=gain.topk(count).indices;selected=selected[gain[selected]>0]
    assert len(selected)>0
    result=dict(scope='Post hoc FIT-only selection; already-open CAL confirmation is descriptive, not promotion',
        selection='Top10percent positive FIT OOF full-vs-latest history gains across localH4/spatialH4/temporal functions',
        selected_functions=len(selected),total_functions=gain.numel(),fit_episodes=len(fit),cal_episodes=len(cal),
        fit_selected_gain=float(fit[:,selected].mean()),fit_all_gain=float(fit.mean()),
        cal_selected_gain=bootstrap_mean(cal[:,selected].mean(1).numpy()),cal_all_gain=bootstrap_mean(cal.mean(1).numpy()),
        selected_by_type=torch.bincount(selected//3888,minlength=3).tolist(),
        source_sha256=pins([Path(__file__),HERE/'GATE_DIAGNOSIS_02.md',OUT/'targets.pt',OUT/'reference/calibration.pt']))
    write(DEST/'sparse_history.json',result);save(DEST/'selected_functions.pt',dict(indices=selected,fit_gain=gain,source_sha256=result['source_sha256']))
    log(**{k:v for k,v in result.items() if k!='source_sha256'});assert not torch.cuda.is_initialized()
if __name__=='__main__':run()
