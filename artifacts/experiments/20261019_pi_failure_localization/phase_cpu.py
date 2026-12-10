"""Favorable-past-information H1 clock identifiability; no learned model calls."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['JAX_PLATFORMS']='cpu'
from study import *
sys.path.insert(0,str(ROOT/'artifacts/experiments/20261012_feasibility'))
import feasibility as FE

def run():
    torch.set_num_threads(4);p=load(BASE/'panel.pt');facts=load(DIAG/'replayed_truth.pt')['facts'];v=facts['visible'];actions=p['actions'];rows=[];worst={};violations=0
    for r in range(200):
        rec={name:facts[name][r].double().numpy() for name in ('hunger','thirst','fatigue','recover')}
        rec.update({name:(v[r,:,1512+j].double()*9).round().numpy() for j,name in enumerate(('health','food','drink','energy'))})
        rec['sleep']=v[r,:,1520].double().numpy();FE.annotate(rec)
        for k,e in FE.check_equations(rec).items():worst[k]=max(worst.get(k,0),e);assert e==0,(r,k,e)
        for t in range(15,31):
            for name,stat in (('hunger','food'),('thirst','drink')):
                c=FE.COUNTERS[name][0].copy()
                for i in range(t-14,t):
                    nxt,pred=FE.step_counter(name,c,rec,i);obs=FE.observed_change(name,rec,i)
                    if obs is not None:nxt=nxt[np.isclose(pred,obs)]
                    c=np.unique(np.round(nxt,3));assert len(c) and np.isclose(c,rec[name][i+1]).any(),(r,t,name,i,'true phase eliminated')
                _,pred=FE.step_counter(name,c,rec,t);_,real=FE.step_counter(name,np.array([rec[name][t]]),rec,t)
                ordinary=not bool(rec['sleep'][t]) and not bool(rec['sleep'][t+1]) and int(actions[r,t]) not in (5,6) and rec[stat][t]>0
                if ordinary:assert not rec['_'+name+'_reset'][t]
                actual_drop=rec[stat][t+1]<rec[stat][t]-.5
                rows.append(dict(root=r,depth=t-14,counter=stat,candidates=len(c),next_event_identified=len(set(pred.tolist()))==1,
                    true_event=int(real[0]),factual_drop=bool(actual_drop),ordinary=bool(ordinary)))
    def summarize(rr):
        return dict(transitions=len(rr),episodes=len({x['root'] for x in rr}),identified=sum(x['next_event_identified'] for x in rr),
            factual_decrements=sum(x['factual_drop'] for x in rr),identified_factual_decrements=sum(x['factual_drop'] and x['next_event_identified'] for x in rr),
            candidate_count_mean=float(np.mean([x['candidates'] for x in rr])) if rr else None)
    source=pins([*implementation(),HERE/'PHASE_AMENDMENT.md',Path(__file__),Path(FE.__file__),BASE/'panel.pt',DIAG/'replayed_truth.pt'])
    out=dict(complete=True,source_equation_max_error=worst,true_phase_eliminations=violations,
        interpretation='Ambiguity remains despite privileged past reset annotations; no future inputs are claimed deployable.',
        counters={s:{q:summarize([x for x in rows if x['counter']==s and (q=='all_conditional' or x['ordinary'])]) for q in ('ordinary','all_conditional')} for s in ('food','drink')},source_sha256=source)
    write(OUT/'phase_identifiability.json',out);save(OUT/'phase_rows.pt',dict(rows=rows,source_sha256=source));print(json.dumps(out['counters'],indent=2),flush=True)

if __name__=='__main__':run()
