"""FIT-only diagnostic next-mob marginals; never changes the world or sampler."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['JAX_PLATFORMS']='cpu'
from study import *
from fit_cpu import fit,predict
from score_cpu import discrimination
from torch.nn import functional as F
import gc
CELLS=[i for i in range(63) if i!=31]

def design_map(current,action,rep=None,future=None,prior=False):
    n=len(current);pieces=[]
    if not prior:pieces.append(current[:,CELLS].float())
    if rep is not None:
        pieces.append(rep['belief'][:,CELLS].float());pieces.append(rep['action_belief'][:,None].expand(-1,62,-1).float())
    if future is not None:pieces.append(future[:,CELLS].float())
    pieces.extend([F.one_hot(action.long(),17).float()[:,None].expand(-1,62,-1),torch.eye(63)[CELLS][None].expand(n,-1,-1)])
    return torch.cat(pieces,-1).flatten(0,1).double()

def ratio_ci(num,den):
    a=num.double().numpy();b=den.double().numpy();g=np.random.default_rng(2026101901);ix=g.integers(len(a),size=(4000,len(a)))
    aa=a[ix].sum(-1);bb=b[ix].sum(-1);v=aa[bb>0]/bb[bb>0];q=np.quantile(v,[.025,.975]) if len(v) else [np.nan,np.nan]
    return dict(mean=float(a.sum()/b.sum()) if b.sum() else None,low=float(q[0]) if len(v) else None,high=float(q[1]) if len(v) else None)

def run():
    torch.set_num_threads(4);tape=load(OUTCOME/'train_tape.pt');allids=torch.where(tape['length']==15)[0];valid=np.load(BASE/'layouts_valid.npy')
    ids=allids[torch.from_numpy(valid[tape['row'][allids].numpy()].astype(bool))];split=np.asarray(tape['split'])[ids.numpy()]
    fm=torch.from_numpy(split=='FIT');am=torch.from_numpy(split=='AUDIT');weight=tape['weight'][ids].double();labels=load(POOL/'labels.pt');act=labels['actions'][tape['row'][ids],tape['start'][ids]+14]
    layouts=np.load(BASE/'layouts.npy',mmap_mode='r');rr=tape['row'][ids].numpy();ss=tape['start'][ids].numpy()+15
    target=torch.from_numpy(np.asarray(layouts[rr,ss,:,:3]).copy()).float()[:,CELLS];current=torch.from_numpy(np.load(OUTCOME/'current.npy',mmap_mode='r')[ids.numpy(),:63].copy()).float()
    successor=torch.from_numpy(np.load(OUTCOME/'successor.npy',mmap_mode='r')[ids.numpy(),:63].copy()).float();p=load(BASE/'panel.pt')
    dc=p['tokens'][:,15:31,:63].float().flatten(0,1);ds=p['tokens'][:,16:32,:63].float().flatten(0,1);da=p['actions'][:,15:31].flatten()
    truth=p['layouts'][:,16:32,CELLS,:3].bool();cur=p['layouts'][:,15:31,CELLS,:3].bool();fan=load(DIAG/'simulator_fan.pt')['facts']['mob'][:,:,0,CELLS].double()
    cpath=BASE/'learned_innovation/eval_u3000_h01/analysis_contract.json';contract=json.loads(cpath.read_text())
    old=load(MATCHED/'targets.pt');test=torch.tensor([r['episode_id'] in set(contract['TEST']) for r in p['roots']]);assert int(test.sum())==50
    cohorts=dict(bright=old['bright'],reader_TEST50=test)
    common=pins([Path(__file__),HERE/'STOCHASTIC_ACCESS_PROTOCOL.md',HERE/'STOCHASTIC_EXECUTION_AMENDMENT.md',HERE/'fit_cpu.py',HERE/'score_cpu.py',
        OUTCOME/'train_tape.pt',OUTCOME/'current.npy',OUTCOME/'successor.npy',BASE/'layouts.npy',BASE/'layouts_valid.npy',BASE/'layouts.json',POOL/'labels.pt',BASE/'panel.pt',DIAG/'simulator_fan.pt',cpath,MATCHED/'targets.pt'])
    report={};saved={};sources=dict(common)
    for name in NAMES:
        fp=OUT/f'map_features_{name}.pt'
        if not fp.exists():print(json.dumps(dict(waiting_for_map=name)),flush=True);continue
        z=load(fp);assert torch.equal(z['indices'],ids) and z['precision']=='FP32/IEEE' and z['native_repeat_bit_equal'];src={**common,**pins([fp])};hp=OUT/f'map_heads_{name}.pt'
        if hp.exists():h=load(hp);assert h['source_sha256']==src;heads=h['heads'];audit=h['audit']
        else:
            heads={};audit={};yy=target.flatten(0,1).double();ff=fm.repeat_interleave(62);aa=am.repeat_interleave(62)
            for q in ('prior','anchor','belief','successor'):
                x=design_map(current,act,rep=z['train'] if q=='belief' else None,future=successor if q=='successor' else None,prior=q=='prior')
                head=fit(x[ff],yy[ff],weight[fm].repeat_interleave(62));heads[q]=head
                pp=predict(head,x[aa]).clamp(0,1);aw=weight[am].repeat_interleave(62);audit[q]=((pp.double()-yy[aa]).square()*aw[:,None]).sum(0).div(aw.sum()).tolist()
                print(json.dumps(dict(stage='map_probe_fit',name=name,route=q,audit_Brier=audit[q])),flush=True);del x;gc.collect()
            save(hp,dict(complete=True,heads=heads,audit=audit,source_sha256=src))
        sources.update(pins([fp,hp]));pred={}
        devrep={k:v.flatten(0,1) for k,v in z['dev'].items()}
        for q in heads:
            x=design_map(dc,da,rep=devrep if q=='belief' else None,future=ds if q=='successor' else None,prior=q=='prior')
            pred[q]=predict(heads[q],x).clamp(0,1).reshape(200,16,62,3).double();del x;gc.collect()
        pred.update({f'native_{r}':v[:,:,:,CELLS].double().mean(1) for r,v in z['native_mob'].items()})
        pred['copy_exact_current']=cur.double();report[name]=dict(audit_Brier=audit,routes={});saved[name]=pred
        for q,prob in pred.items():
            row={};native_ref=pred['native_bank'];M=z['native_mob']['bank'].shape[1]
            correction=prob*(1-prob)/(M-1) if q.startswith('native_') and M>1 else torch.zeros_like(prob)
            ref_correction=native_ref*(1-native_ref)/(M-1) if M>1 else torch.zeros_like(native_ref)
            for j,kind in enumerate(('zombie','cow','skeleton')):
                row[kind]={}
                for sub,mask in (('all',torch.ones_like(truth[...,j])),('current_empty_cell',~cur[...,j]),('current_type_absent',~cur[...,j].any(-1)[...,None].expand(-1,-1,62))):
                    y=truth[...,j].double();sq=(prob[...,j]-y).square()-correction[...,j];ref=(native_ref[...,j]-y).square()-ref_correction[...,j];den=mask.flatten(1).sum(-1)
                    error=(sq*mask).flatten(1).sum(-1);diff=((sq-ref)*mask).flatten(1).sum(-1)
                    rr=discrimination(prob[...,j][mask][None],truth[...,j][mask][None]);rr.update(episodes=int(mask.flatten(1).any(-1).sum()),positive_episodes=int((truth[...,j]&mask).flatten(1).any(-1).sum()),
                        Brier=float(((prob[...,j]-y).square()*mask).sum()/mask.sum()),corrected_Brier=ratio_ci(error,den),corrected_Brier_minus_native_bank=ratio_ci(diff,den))
                    for base in ('anchor','prior'):
                        base_sq=(pred[base][...,j]-y).square();rr['Brier_minus_'+base]=ratio_ci(((sq-base_sq)*mask).flatten(1).sum(-1),den)
                    row[kind][sub]=rr
                # All 32 exact simulator successors, same initial root/history/action as the forecast.
                fsq=(prob[:,None,0,:,j]-fan[...,j]).square().mean(1)-correction[:,0,:,j]
                nfsq=(native_ref[:,None,0,:,j]-fan[...,j]).square().mean(1)-ref_correction[:,0,:,j]
                row[kind]['H1_fan']=dict(expected_Brier=float(fsq.mean()),minus_native_bank=boot((fsq-nfsq).mean(-1)))
                row[kind]['cohorts']={}
                for cohort,cm in cohorts.items():
                    yy=truth[cm,...,j];pp=prob[cm,...,j];ss=(pp-yy.double()).square()-correction[cm,...,j]
                    mm=(native_ref[cm,...,j]-yy.double()).square()-ref_correction[cm,...,j]
                    cc=discrimination(pp,yy);cc.update(episodes=int(cm.sum()),corrected_Brier=float(ss.mean()),minus_native_bank=boot((ss-mm).flatten(1).mean(-1)))
                    row[kind]['cohorts'][cohort]=cc
            report[name]['routes'][q]=row
        print(json.dumps(dict(stochastic_access_scored=name,belief_zombie=report[name]['routes']['belief']['zombie']['all'])),flush=True)
    write(OUT/'stochastic_access.json',dict(complete=len(report)==3,models=report,source_sha256=sources,probabilities_are_marginals=True,world_training=False))
    save(OUT/'stochastic_access_rows.pt',dict(probabilities=saved,truth=truth,current=cur,source_sha256=sources));assert not torch.cuda.is_initialized()

if __name__=='__main__':run()
