"""Local counter accessibility and paired latest-frame effects, episode CIs."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['JAX_PLATFORMS']='cpu'
from study import *
from fit_cpu import design,predict,project
import direct_coherence as C
import scroll

def mean(x):return float(torch.as_tensor(x).double().mean())
def energy(x,y):
    x=x.double();y=y.double();m=x.shape[1]
    spread=torch.cdist(x,x,compute_mode='donot_use_mm_for_euclid_dist').sum((1,2))/(m*(m-1)) if m>1 else 0
    return ((x-y[:,None]).norm(dim=-1).mean(1)-.5*spread)/np.sqrt(x.shape[-1])
def discrimination(score,y):
    z=score.double().flatten().numpy();t=y.bool().flatten().numpy();assert np.isfinite(z).all()
    # Threshold-grouped AP and pairwise AUROC, including half credit for ties.
    order=np.argsort(-z,kind='stable');zz=z[order];yy=t[order].astype(np.int64)
    ends=np.r_[np.flatnonzero(np.diff(zz)!=0),len(zz)-1];tp=np.cumsum(yy)[ends];fp=ends+1-tp
    pg=np.diff(np.r_[0,tp]);ng=np.diff(np.r_[0,fp]);positive=int(t.sum());negative=len(t)-positive
    auc=float((pg*(negative-fp+.5*ng)).sum()/(positive*negative)) if positive and negative else None
    ap=float((pg*tp/(ends+1)).sum()/positive) if positive else None
    return dict(n=len(t),positive=positive,episodes=int(y.any(-1).sum()),prevalence=float(t.mean()),AUROC=auc,AP=ap)

def run():
    torch.set_num_threads(4);assert not torch.cuda.is_initialized()
    panel=load(BASE/'panel.pt');v=load(BASE/'snap_visible.pt')['visible'][:,15:32]
    truth=torch.cat([v[...,1512:1516],v[...,1522:1534]],-1).double()*9;delta=truth[:,1:]-truth[:,:-1]
    actual=load(DIAG/'decoded_actual.pt');bank=load(BASE/'snap_bank_readers.pt');act=panel['actions'][:,15:31]
    root=actual['hud'][:,:-1].float();current=panel['tokens'][:,15:31,63:].float().flatten(0,1);action=act.flatten()
    mob=panel['layouts'][:,16:32,:,:3].bool().clone();mob[:,:,31]=False
    position=load(DIAG/'replayed_truth.pt')['facts']['position'][:,15:32];dp=position[:,1:]-position[:,:-1]
    sh=torch.full((200,16),-1,dtype=torch.long)
    for i,s in enumerate(scroll.SHIFTS):sh[(dp==torch.tensor(s)).all(-1)]=i
    assert (sh>=0).all()
    sources=pins([*implementation(),Path(__file__),HERE/'fit_cpu.py',BASE/'panel.pt',BASE/'snap_visible.pt',BASE/'snap_bank_readers.pt',DIAG/'decoded_actual.pt',DIAG/'replayed_truth.pt'])
    report=dict(complete=False,episodes=200,local_transitions=3200,counter_events={nm:dict(up=int((delta[...,j]>=.5).sum()),down=int((delta[...,j]<=-.5).sum())) for j,nm in enumerate(COUNTERS)},probes={},feedback={},source_sha256=sources)
    raw={};probe_raw={}
    for name in NAMES:
        fp=OUT/f'feedback_{name}.pt';hp=OUT/f'probes_{name}.pt'
        if not fp.exists() or not hp.exists():print(json.dumps(dict(waiting_for=name,feedback=fp.exists(),probes=hp.exists())),flush=True);continue
        f=load(fp);head=load(hp);sources.update(pins([fp,hp]));features=f['features'];belief=torch.cat([features['belief_hud'].float(),features['action_belief'][:,:,None].expand(-1,-1,18,-1).float()],-1).flatten(0,1)
        reps=dict(anchor=None,belief_pca=project(head['pca'],belief).float(),belief_full=belief,emitted=features['emitted_hud'].float().flatten(0,1),successor=panel['tokens'][:,16:32,63:].float().flatten(0,1))
        predictions={}
        for route,r in reps.items():
            token=predict(head['heads'][route],design(current,r,action)).reshape(200,16,18,192)
            predictions[route]=C._linear(bank['heads']['hud'],token.flatten(-2),True).double()-root.double()
        predictions['native_reader']=f['arms']['all_real']['hud'][:,0].double()-root.double()
        predictions['real_reader']=actual['hud'][:,1:].double()-root.double()
        predictions['copy']=torch.zeros_like(delta)
        probe_raw[name]=predictions;report['probes'][name]={};base=(predictions['emitted']-delta).square();anchor=(predictions['anchor']-delta).square()
        for route,d in predictions.items():
            err=d-delta;row=dict(counters={},events={})
            for j,nm in enumerate(COUNTERS):
                row['counters'][nm]=dict(MAE=mean(err[...,j].abs()),MSE=mean(err[...,j].square()),MSE_minus_emitted=boot((err[...,j].square()-base[...,j]).mean(-1)),
                    MSE_minus_anchor=boot((err[...,j].square()-anchor[...,j]).mean(-1)),pred_mean_delta=mean(d[...,j]),real_mean_delta=mean(delta[...,j]))
            for j,nm in enumerate(COUNTERS[:4]):row['events'][nm+'_down']=discrimination(-d[...,j],delta[...,j]<=-.5)
            row['events']['inventory_gain']=discrimination(d[...,4:].amax(-1),(delta[...,4:]>=.5).any(-1))
            report['probes'][name][route]=row
        report['feedback'][name]={};raw[name]={}
        for h in HORIZONS:
            k=h-1;report['feedback'][name][str(h)]={};raw[name][str(h)]={}
            for q,z in f['arms'].items():
                error=z['hud'][:,:,k].double().mean(1)-truth[:,h];native=f['arms']['native']['hud'][:,:,k].double().mean(1)-truth[:,h]
                fresh=f['arms']['all_real']['hud'][:,:,k].double().mean(1)-truth[:,h]
                row=dict(counters={},mob={},camera={})
                raw[name][str(h)][q]={}
                for j,nm in enumerate(COUNTERS):
                    e=error[:,j].abs();raw[name][str(h)][q][nm+'_MAE']=e
                    row['counters'][nm]=dict(MAE=mean(e),MAE_minus_native=boot(e-native[:,j].abs()),MAE_minus_all_real=boot(e-fresh[:,j].abs()))
                for r in ('real','bank'):
                    x=z['mob'][r][:,:,k].float().flatten(-2);y=mob[:,k].float().flatten(-2);es=energy(x,y)
                    nes=energy(f['arms']['native']['mob'][r][:,:,k].float().flatten(-2),y);fes=energy(f['arms']['all_real']['mob'][r][:,:,k].float().flatten(-2),y)
                    adj=z['mob'][r][:,:,k,[22,30,32,40],0].any(-1).double().mean(1);ya=mob[:,k,[22,30,32,40],0].any(-1)
                    row['mob'][r]=dict(occupancy_ES=mean(es),ES_minus_native=boot(es-nes),ES_minus_all_real=boot(es-fes),adjacent_zombie_pred=mean(adj),adjacent_zombie_real=mean(ya),adjacency_Brier=mean((adj-ya.double()).square()))
                    raw[name][str(h)][q]['mob_'+r+'_ES']=es
                move=(act[:,k]>=1)&(act[:,k]<=4);err=(z['shift'][:,:,k]!=sh[:,k,None]).double().mean(1)
                row['camera']=dict(attempts=int(move.sum()),error=mean(err[move]),error_CI=boot(err,move))
                report['feedback'][name][str(h)][q]=row
        print(json.dumps(dict(scored=name,health_belief_AP=report['probes'][name]['belief_pca']['events']['health_down']['AP'],drink_belief_AP=report['probes'][name]['belief_pca']['events']['drink_down']['AP'])),flush=True)
    report['complete']=len(report['feedback'])==len(NAMES);write(OUT/'scores.json',report)
    save(OUT/'score_rows.pt',dict(feedback=raw,probe_delta=probe_raw,truth_delta=delta,source_sha256=sources))
    assert not torch.cuda.is_initialized()

if __name__=='__main__':run()
