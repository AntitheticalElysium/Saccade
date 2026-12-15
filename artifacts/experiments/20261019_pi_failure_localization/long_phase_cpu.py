"""31-frame panel's extra clock evidence, all initial phases remain possible."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['JAX_PLATFORMS']='cpu'
from study import *
sys.path.insert(0,str(ROOT/'artifacts/experiments/20261012_feasibility'))
import feasibility as FE

def run():
    torch.set_num_threads(4);p=load(BASE/'panel.pt');f=load(DIAG/'replayed_truth.pt')['facts'];v=f['visible'];rows={s:dict(short=torch.zeros(200,16,dtype=torch.bool),long=torch.zeros(200,16,dtype=torch.bool),ordinary=torch.zeros(200,16,dtype=torch.bool),drop=torch.zeros(200,16,dtype=torch.bool)) for s in ('food','drink')}
    for r in range(200):
        rec={name:f[name][r].double().numpy() for name in ('hunger','thirst','fatigue','recover')};rec['sleep']=v[r,:,1520].numpy()
        rec.update({s:(v[r,:,1512+j].double()*9).round().numpy() for j,s in enumerate(('health','food','drink','energy'))});FE.annotate(rec)
        assert all(x==0 for x in FE.check_equations(rec).values())
        for t in range(15,31):
            for name,stat in (('hunger','food'),('thirst','drink')):
                for arm,start in (('short',t-14),('long',0)):
                    c=FE.COUNTERS[name][0].copy()
                    for i in range(start,t):
                        cc,pred=FE.step_counter(name,c,rec,i);obs=FE.observed_change(name,rec,i)
                        if obs is not None:cc=cc[np.isclose(pred,obs)]
                        c=np.unique(np.round(cc,3));assert len(c) and np.isclose(c,rec[name][i+1]).any()
                    _,pred=FE.step_counter(name,c,rec,t);rows[stat][arm][r,t-15]=len(set(pred.tolist()))==1
                rows[stat]['ordinary'][r,t-15]=bool(not rec['sleep'][t] and not rec['sleep'][t+1] and int(p['actions'][r,t]) not in (5,6) and rec[stat][t]>0)
                rows[stat]['drop'][r,t-15]=bool(rec[stat][t+1]<rec[stat][t]-.5)
    source=pins([Path(__file__),HERE/'LONG_HISTORY_PROTOCOL.md',Path(FE.__file__),BASE/'panel.pt',DIAG/'replayed_truth.pt']);summary={}
    for stat,z in rows.items():
        old=load(OUT/'phase_rows.pt')['rows'];expected=torch.tensor([x['next_event_identified'] for x in old if x['counter']==stat]).reshape(200,16)
        assert torch.equal(z['short'],expected)
        summary[stat]={q:dict(n=int(mask.sum()),short_identified=int((mask&z['short']).sum()),long_identified=int((mask&z['long']).sum()),
            newly_identified=int((mask&z['long']&~z['short']).sum())) for q,mask in (('all',torch.ones_like(z['drop'])),('drops',z['drop']),('ordinary_drops',z['drop']&z['ordinary']))}
    save(OUT/'long_phase_rows.pt',dict(complete=True,rows=rows,source_sha256=source));write(OUT/'long_phase.json',dict(complete=True,summary=summary,source_sha256=source));print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':run()
