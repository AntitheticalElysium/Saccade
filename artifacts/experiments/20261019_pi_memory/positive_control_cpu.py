"""Registered controls on the newly extended cache; reuse the existing FIT-only head."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
from common import *
sys.path.insert(0,str(ROOT/'artifacts/experiments/20261019_pi_failure_localization'))
from fit_cpu import design,predict
import direct_coherence as C
import importlib.util
sp=importlib.util.spec_from_file_location('localization_metrics',ROOT/'artifacts/experiments/20261019_pi_failure_localization/score_cpu.py');MET=importlib.util.module_from_spec(sp);sp.loader.exec_module(MET)
def run():
    torch.set_num_threads(4);tok=load(OUT/'evaluation/tokens.pt')['tokens'];truth=load(OUT/'evaluation/frames_truth.pt');v=truth['facts']['visible'].double();R=len(v)
    bank=load(BASE/'snap_bank_readers.pt');hp=OLD/'probes_pi_s1.pt';head=load(hp)['heads']['successor'];action=truth['actions'][:,62:78].flatten()
    cur=tok[:,62:78,63:].float();future=tok[:,63:79,63:].float();fit=predict(head,design(cur.flatten(0,1),future.flatten(0,1),action)).reshape(R,16,18,192)
    def hud(x):return C._linear(bank['heads']['hud'],x.flatten(-2),True).double()
    prior=hud(cur);pred=dict(copy=torch.zeros(R,16,16,dtype=torch.float64),real_successor_reader=hud(future)-prior,fitted_real_successor=hud(fit)-prior)
    exact=torch.cat([v[...,1512:1516],v[...,1522:1534]],-1)*9;delta=exact[:,63:79]-exact[:,62:78];result={}
    for q,d in pred.items():
        row={}
        for j,k in enumerate(('health','food','drink','energy')):
            z=MET.discrimination(-d[...,j],delta[...,j]<=-.5);z['MSE']=float((d[...,j]-delta[...,j]).square().mean());row[k]=z
        result[q]=row
    assert all(result[q][k]['AUROC']>.999 for q in ('real_successor_reader','fitted_real_successor') for k in ('health','food','drink','energy'))
    source=pins([Path(__file__),HERE/'PROTOCOL.md',OUT/'evaluation/tokens.pt',OUT/'evaluation/frames_truth.pt',BASE/'snap_bank_readers.pt',hp,Path(MET.__file__)])
    write(OUT/'evaluation/positive_controls.json',dict(complete=True,episodes=R,FIT_head_reused=True,new_fitting=False,results=result,source_sha256=source))
    print(json.dumps(result),flush=True)
if __name__=='__main__':run()
