"""Analyze changes and current-counter offsets; never feeds corrected labels."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
from study import *
from score_cpu import discrimination

def mean(x):return float(torch.as_tensor(x).double().mean())
def run():
    torch.set_num_threads(4);v=load(BASE/'snap_visible.pt')['visible'][:,15:32]
    y=torch.cat([v[...,1512:1516],v[...,1522:1534]],-1).double()*9;dy=y[:,1:]-y[:,:-1];actual=load(DIAG/'decoded_actual.pt')['hud'].double()
    src=pins([Path(__file__),HERE/'FEEDBACK_AMENDMENT.md',HERE/'score_cpu.py',BASE/'snap_visible.pt',DIAG/'decoded_actual.pt']);report={};raw={}
    for name in NAMES:
        fp=OUT/f'feedback_{name}.pt'
        if not fp.exists():continue
        z=load(fp);src.update(pins([fp]));native=z['arms']['native']['hud'].double();M=native.shape[1]
        before=torch.cat([actual[:,None,:1].expand(-1,M,-1,-1),native[:,:,:-1]],2)
        predictions={q:a['hud'].double()-(before if q=='native' else actual[:,None,:-1]) for q,a in z['arms'].items()}
        predictions['copy_current']=torch.zeros_like(native);report[name]={};raw[name]=predictions
        for q,d in predictions.items():
            report[name][q]=dict(all={},by_depth={},events={});e=d.mean(1)-dy
            for j,nm in enumerate(COUNTERS):
                row=dict(MAE=mean(e[...,j].abs()),MSE=mean(e[...,j].square()),MSE_minus_copy=boot((e[...,j].square()-dy[...,j].square()).mean(-1)))
                if j<4:
                    event=dy[...,j]<=-.5;row.update(drop_discrimination=discrimination(-d[...,j].mean(1),event),mean_pred_delta_on_drops=mean(d[...,j].mean(1)[event]),mean_real_delta_on_drops=mean(dy[...,j][event]))
                report[name][q]['all'][nm]=row
            for H in HORIZONS:
                report[name][q]['by_depth'][str(H)]={}
                for j,nm in enumerate(COUNTERS):
                    err=e[:,H-1,j];ne=predictions['native'].mean(1)[:,H-1,j]-dy[:,H-1,j]
                    report[name][q]['by_depth'][str(H)][nm]=dict(MAE=mean(err.abs()),MSE=mean(err.square()),MAE_minus_native=boot(err.abs()-ne.abs()))
        # Exact semantic error decomposition: inherited current offset + increment error.
        endpoint=native-y[:,None,1:];offset=before-y[:,None,:-1];ie=predictions['native']-dy[:,None]
        assert torch.allclose(endpoint,offset+ie,atol=1e-12,rtol=0)
        report[name]['native_decomposition']={nm:dict(endpoint_MAE=mean(endpoint[...,j].abs()),current_offset_MAE=mean(offset[...,j].abs()),increment_error_MAE=mean(ie[...,j].abs())) for j,nm in enumerate(COUNTERS)}
    write(OUT/'increments.json',dict(complete=len(report)==3,models=report,source_sha256=src));save(OUT/'increment_rows.pt',dict(delta=raw,truth_delta=dy,source_sha256=src))
    print(json.dumps({n:{q:{c:round(r['all'][c]['MAE'],4) for c in ('health','food','drink')} for q,r in d.items() if q!='native_decomposition'} for n,d in report.items()},indent=2),flush=True)
    assert not torch.cuda.is_initialized()

if __name__=='__main__':run()
