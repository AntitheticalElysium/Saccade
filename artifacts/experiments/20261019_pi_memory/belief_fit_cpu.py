"""Fixed anchored token readouts; no DEV fitting/calibration or model selection."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
from common import *
sys.path.insert(0,str(ROOT/'artifacts/experiments/20261019_pi_failure_localization'))
from fit_cpu import design,fit,predict
import direct_coherence as C
import importlib.util
sp=importlib.util.spec_from_file_location('localization_metrics',ROOT/'artifacts/experiments/20261019_pi_failure_localization/score_cpu.py');MET=importlib.util.module_from_spec(sp);sp.loader.exec_module(MET)
def rep(z):return torch.cat([z['belief_hud'].float(),z['action_belief'].float()[...,None,:].expand(*z['action_belief'].shape[:-1],18,256)],-1)
def features(cur,r,action,length):
    # Same 49-level history-availability covariate in every route, including the reset arm.
    return torch.cat([design(cur,r,action),F.one_hot(length.long()-15,49).double()[:,None].expand(-1,18,-1).flatten(0,1)],-1)
from torch.nn import functional as F
def run():
    torch.set_num_threads(4);tape_path=ROOT/'artifacts/eda/pi_outcome_evaluation_v1/train_tape.pt';tape=load(tape_path);ids=torch.where(tape['length']==15)[0];split=np.asarray(tape['split'])[ids.numpy()]
    fm=torch.from_numpy(split=='FIT');am=torch.from_numpy(split=='AUDIT');wt=tape['weight'][ids].double();lab=load(POOL/'labels.pt');action=lab['actions'][tape['row'][ids],tape['start'][ids]+14]
    cp=ROOT/'artifacts/eda/pi_outcome_evaluation_v1/current.npy';fp=ROOT/'artifacts/eda/pi_outcome_evaluation_v1/successor.npy';cur=torch.from_numpy(np.load(cp,mmap_mode='r')[ids.numpy(),63:].copy()).float();future=torch.from_numpy(np.load(fp,mmap_mode='r')[ids.numpy(),63:].copy()).float()
    tok=load(OUT/'evaluation/tokens.pt')['tokens'];truth=load(OUT/'evaluation/frames_truth.pt');v=truth['facts']['visible'].double();y=torch.cat([v[...,1512:1516],v[...,1522:1534]],-1)*9;dy=y[:,63:79]-y[:,62:78]
    bank=load(BASE/'snap_bank_readers.pt');realcur=C._linear(bank['heads']['hud'],tok[:,62:78,63:].float().flatten(-2),True).double();dc=tok[:,62:78,63:].float().flatten(0,1);da=truth['actions'][:,62:78].flatten();available=torch.full((len(dc),),63)
    phase=load(OUT/'evaluation/phase_rows.pt')['rows'];src=pins([Path(__file__),HERE/'PROTOCOL.md',HERE/'TARGET_SAMPLING_AMENDMENT.md',tape_path,cp,fp,POOL/'labels.pt',OUT/'evaluation/tokens.pt',OUT/'evaluation/frames_truth.pt',OUT/'evaluation/phase_rows.pt',BASE/'snap_bank_readers.pt'])
    report={};raw={}
    for p in sorted(q for q in (OUT/'belief').glob('*_s*.pt') if not q.name.startswith('heads_')):
        z=load(p);assert z['complete'] and torch.equal(z['indices'],ids);heads={};rows={};raw[p.stem]={};src.update(pins([p]));path=OUT/f'belief/heads_{p.stem}.pt'
        for cap in ('15','63'):
            zz=z['results'][cap];length=tape['start'][ids]+15;r=rep(zz['train']);dr=rep(zz['dev']).flatten(0,1)
            x=features(cur,r,action,length);f=fm.repeat_interleave(18);aa=am.repeat_interleave(18);h=fit(x[f],future.flatten(0,1).double()[f],wt[fm].repeat_interleave(18));heads[cap]=h
            token=predict(h,features(dc,dr,da,available)).reshape(len(tok),16,18,192);d=C._linear(bank['heads']['hud'],token.flatten(-2),True).double()-realcur;raw[p.stem][cap]=d
            row=dict(events={},MSE={},phase_strata={})
            for j,k in enumerate(('health','food','drink','energy')):
                row['events'][k]=MET.discrimination(-d[...,j],dy[...,j]<=-.5);row['MSE'][k]=float((d[...,j]-dy[...,j]).square().mean())
            for j,k in ((1,'food'),(2,'drink')):
                mask=phase[k]['ordinary']&phase[k]['long']&~phase[k]['short'];rr=MET.discrimination(-d[...,j][mask][None],(dy[...,j]<=-.5)[mask][None]);rr['episodes']=int(mask.any(1).sum());rr['MSE']=float((d[...,j]-dy[...,j])[mask].square().mean());row['phase_strata'][k]=rr
            pp=predict(h,x[aa]);aw=wt[am].repeat_interleave(18);row['AUDIT_token_MSE']=float(((pp-future.flatten(0,1)[aa]).square().mean(-1)*aw).sum()/aw.sum());rows[cap]=row
        save(path,dict(complete=True,heads=heads,source_sha256=pins([p,Path(__file__)]) ));report[p.stem]=rows;print(json.dumps(dict(stage='belief_fitted',model=p.stem,drink={c:r['events']['drink'] for c,r in rows.items()})),flush=True)
    write(OUT/'belief_scores.json',dict(complete=len(report)==6,models=report,source_sha256=src));save(OUT/'belief_score_rows.pt',dict(complete=len(report)==6,delta=raw,truth_delta=dy,source_sha256=src))
if __name__=='__main__':run()
