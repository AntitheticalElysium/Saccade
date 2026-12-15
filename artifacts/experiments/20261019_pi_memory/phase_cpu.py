"""Clock evidence in exactly the registered 145-root long-history cohort."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
from common import *
sys.path.insert(0,str(ROOT/'artifacts/experiments/20261012_feasibility'))
import feasibility as FE
def run():
    z=load(OUT/'evaluation/frames_truth.pt');f=z['facts'];v=f['visible'];R=len(v)
    rows={s:dict(short=torch.zeros(R,16,dtype=torch.bool),long=torch.zeros(R,16,dtype=torch.bool),ordinary=torch.zeros(R,16,dtype=torch.bool),drop=torch.zeros(R,16,dtype=torch.bool)) for s in ('food','drink')}
    for r in range(R):
        rec={name:f[name][r].double().numpy() for name in ('hunger','thirst','fatigue','recover')};rec['sleep']=v[r,:,1520].numpy()
        rec.update({s:(v[r,:,1512+j].double()*9).round().numpy() for j,s in enumerate(('health','food','drink','energy'))});FE.annotate(rec)
        assert all(x==0 for x in FE.check_equations(rec).values())
        for k in range(16):
            t=62+k
            for name,stat in (('hunger','food'),('thirst','drink')):
                for arm,start in (('short',t-14),('long',t-62)):
                    c=FE.COUNTERS[name][0].copy()
                    for i in range(start,t):
                        cc,pred=FE.step_counter(name,c,rec,i);obs=FE.observed_change(name,rec,i)
                        if obs is not None:cc=cc[np.isclose(pred,obs)]
                        c=np.unique(np.round(cc,3));assert len(c) and np.isclose(c,rec[name][i+1]).any()
                    _,pred=FE.step_counter(name,c,rec,t);rows[stat][arm][r,k]=len(set(pred.tolist()))==1
                rows[stat]['ordinary'][r,k]=bool(not rec['sleep'][t] and not rec['sleep'][t+1] and int(z['actions'][r,t]) not in (5,6) and rec[stat][t]>0)
                rows[stat]['drop'][r,k]=bool(rec[stat][t+1]<rec[stat][t]-.5)
    old=load(OLD/'long_phase_rows.pt')['rows'];summary={}
    for stat,a in rows.items():
        assert torch.equal(a['short'],old[stat]['short'][z['indices']])
        summary[stat]={q:dict(n=int(mask.sum()),short_identified=int((mask&a['short']).sum()),long_identified=int((mask&a['long']).sum()),
            independent_episodes=int(mask.any(1).sum())) for q,mask in (('all',torch.ones_like(a['drop'])),('drops',a['drop']),('ordinary_drops',a['drop']&a['ordinary']))}
    src=pins([HERE/'PROTOCOL.md',HERE/'TARGET_SAMPLING_AMENDMENT.md',Path(__file__),Path(FE.__file__),OUT/'evaluation/frames_truth.pt',OLD/'long_phase_rows.pt'])
    save(OUT/'evaluation/phase_rows.pt',dict(complete=True,rows=rows,source_sha256=src));write(OUT/'evaluation/phase.json',dict(complete=True,summary=summary,source_sha256=src));print(json.dumps(summary),flush=True)
if __name__=='__main__':run()
