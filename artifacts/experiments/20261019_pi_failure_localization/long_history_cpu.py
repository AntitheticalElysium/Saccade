"""Matched uncompressed short/older/synthetic-prefix readouts, CPU FIT only."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['JAX_PLATFORMS']='cpu'
from study import *
from fit_cpu import design,fit,predict
from score_cpu import discrimination
import direct_coherence as C
from torch.nn import functional as F

def features(current,rep,action,length):
    x=design(current,rep,action);ll=F.one_hot(length.long()-15,17).double()[:,None].expand(-1,18,-1).flatten(0,1)
    return torch.cat([x,ll],-1)

def belief(z):
    x=z['belief_hud'].float();a=z['action_belief'].float()
    return torch.cat([x,a[...,None,:].expand(*a.shape[:-1],18,256)],-1)

def run():
    torch.set_num_threads(4);tape=load(OUTCOME/'train_tape.pt');ids=torch.where(tape['length']==15)[0];split=np.asarray(tape['split'])[ids.numpy()]
    fm=torch.from_numpy(split=='FIT');am=torch.from_numpy(split=='AUDIT');weight=tape['weight'][ids].double();labels=load(POOL/'labels.pt')
    action=labels['actions'][tape['row'][ids],tape['start'][ids]+14]
    current=torch.from_numpy(np.array(np.load(OUTCOME/'current.npy',mmap_mode='r')[ids.numpy(),63:])).float()
    successor=torch.from_numpy(np.array(np.load(OUTCOME/'successor.npy',mmap_mode='r')[ids.numpy(),63:])).float()
    p=load(BASE/'panel.pt');bank=load(BASE/'snap_bank_readers.pt');obs=load(DIAG/'decoded_actual.pt')['hud'].double()
    v=load(BASE/'snap_visible.pt')['visible'][:,15:32];y=torch.cat([v[...,1512:1516],v[...,1522:1534]],-1).double()*9;dy=y[:,1:]-y[:,:-1]
    dc=p['tokens'][:,15:31,63:].float().flatten(0,1);da=p['actions'][:,15:31].flatten();dl=torch.arange(16,32).repeat(200)
    phase=load(OUT/'long_phase_rows.pt')['rows']
    report={};raw={};common=pins([Path(__file__),HERE/'LONG_HISTORY_PROTOCOL.md',HERE/'LONG_HISTORY_EXECUTION_AMENDMENT.md',HERE/'fit_cpu.py',HERE/'score_cpu.py',OUT/'long_phase_rows.pt',OUTCOME/'train_tape.pt',OUTCOME/'current.npy',OUTCOME/'successor.npy',BASE/'panel.pt',BASE/'snap_bank_readers.pt',DIAG/'decoded_actual.pt',BASE/'snap_visible.pt']);all_sources=dict(common)
    for name in NAMES:
        path=OUT/f'long_history_{name}.pt'
        if not path.exists():print(json.dumps(dict(waiting_for=name)),flush=True);continue
        z=load(path);assert torch.equal(z['indices'],ids);assert z['native_inputs_and_beliefs_bit_equal']
        assert z['precision']=='FP32/IEEE; matched fresh short baseline'
        reps={q:belief(zz) for q,zz in z['train'].items()}
        dreps={q:belief(zz).flatten(0,1) for q,zz in z['dev'].items()}
        source={**common,**pins([path,HERE/'LONG_HISTORY_EXECUTION_AMENDMENT.md'])};dest=OUT/f'long_heads_{name}.pt'
        if dest.exists():hh=load(dest);assert hh['source_sha256']==source;heads=hh['heads'];audit=hh['audit']
        else:
            heads={};audit={};yy=successor.flatten(0,1).double();f=fm.repeat_interleave(18);aa=am.repeat_interleave(18)
            for q,r in reps.items():
                x=features(current,r,action,z['train_length']);h=fit(x[f],yy[f],weight[fm].repeat_interleave(18));heads[q]=h
                e=(predict(h,x[aa]).double()-yy[aa]).square().mean(-1);aw=weight[am].repeat_interleave(18);audit[q]=float((e*aw).sum()/aw.sum())
            save(dest,dict(complete=True,heads=heads,audit=audit,source_sha256=source))
        all_sources.update(pins([path,dest]))
        delta={}
        for q,r in dreps.items():
            token=predict(heads[q],features(dc,r,da,dl)).reshape(200,16,18,192)
            delta[q]=C._linear(bank['heads']['hud'],token.flatten(-2),True).double()-obs[:,:-1]
        raw[name]=delta;report[name]=dict(audit_token_MSE=audit,routes={})
        for q,d in delta.items():
            row=dict(counters={},events={});e=d-dy
            for j,nm in enumerate(COUNTERS):
                se=(delta['short'][...,j]-dy[...,j]).square();ce=(delta['repeat_prefix'][...,j]-dy[...,j]).square()
                row['counters'][nm]=dict(MAE=float(e[...,j].abs().mean()),MSE=float(e[...,j].square().mean()),MSE_minus_short=boot((e[...,j].square()-se).mean(-1)),MSE_minus_repeat=boot((e[...,j].square()-ce).mean(-1)))
            for j,nm in enumerate(COUNTERS[:4]):row['events'][nm+'_down']=discrimination(-d[...,j],dy[...,j]<=-.5)
            row['events']['inventory_gain']=discrimination(d[...,4:].amax(-1),(dy[...,4:]>=.5).any(-1))
            row['phase_strata']={}
            for j,nm in ((1,'food'),(2,'drink')):
                ph=phase[nm];row['phase_strata'][nm]={}
                for key,mask in (('ordinary_newly_identified',ph['ordinary']&ph['long']&~ph['short']),('ordinary_still_ambiguous',ph['ordinary']&~ph['long'])):
                    rr=discrimination(-d[...,j][mask][None],(dy[...,j]<=-.5)[mask][None]);rr['episodes']=int(mask.any(-1).sum())
                    rr['positive_episodes']=int((mask&(dy[...,j]<=-.5)).any(-1).sum())
                    rr['MSE']=float((d[...,j]-dy[...,j])[mask].square().mean());row['phase_strata'][nm][key]=rr
            row['by_length']={str(L):{nm:discrimination(-d[:,L-16,j:j+1],dy[:,L-16,j:j+1]<=-.5) for j,nm in enumerate(COUNTERS[:4])} for L in range(16,32)}
            report[name]['routes'][q]=row
        print(json.dumps(dict(long_history_scored=name,drink={q:r['events']['drink_down'] for q,r in report[name]['routes'].items()})),flush=True)
    write(OUT/'long_scores.json',dict(complete=len(report)==3,models=report,source_sha256=all_sources));save(OUT/'long_score_rows.pt',dict(delta=raw,truth_delta=dy,source_sha256=all_sources))
    assert not torch.cuda.is_initialized()

if __name__=='__main__':run()
