"""Fixed descriptive diagnostics on saved D/PI forecasts, with copy controls."""
from common import *
import scroll

ADJ=[22,30,32,40]
BLOCKED=[3,4,5,8,9,10,11,12,15,16]

def finite_mean(x):return float(torch.as_tensor(x).double().mean())
def event(p,y):
    p=p.double();y=y.bool();assert p.shape==y.shape
    return dict(n=y.numel(),positive=int(y.sum()),real_rate=finite_mean(y),predicted_rate=finite_mean(p),
        Brier=finite_mean((p-y.double()).square()),
        P_pred_on_positive=finite_mean(p[y]) if y.any() else None,
        P_pred_on_negative=finite_mean(p[~y]) if (~y).any() else None)

def ratios(n,d):
    n=n.double();d=d.double();valid=d>0
    if not d.sum():return dict(numerator=0,denominator=0,rate=None,low=None,high=None)
    g=np.random.default_rng(2026101807);ix=g.integers(len(n),size=(4000,len(n)))
    a=n.numpy()[ix].sum(-1);b=d.numpy()[ix].sum(-1);q=np.quantile(a[b>0]/b[b>0],[.025,.975])
    return dict(numerator=float(n.sum()),denominator=float(d.sum()),episodes=int(valid.sum()),rate=float(n.sum()/d.sum()),low=float(q[0]),high=float(q[1]))

def shift_truth(pos):
    delta=pos[:,1:]-pos[:,:-1];out=torch.full(delta.shape[:2],-1,dtype=torch.long)
    for i,s in enumerate(scroll.SHIFTS):out[(delta==torch.tensor(s)).all(-1)]=i
    assert (out>=0).all();return out

def rule_move(tile,mob,sleep,actions):
    target=torch.tensor([31,30,32,22,40])[actions.clamp(max=4)]
    ti=tile.gather(-1,target[...,None])[...,0]
    mo=mob[...,:3].any(-1).gather(-1,target[...,None])[...,0]
    passable=~torch.isin(ti,torch.tensor(BLOCKED))&~mo
    passable|=ti==14  # lava entry moves (and then terminates); simulator override
    return (actions>=1)&(actions<=4)&~sleep&passable

def run():
    torch.set_num_threads(4)
    p=load(BASE/'panel.pt');sv=load(BASE/'snap_visible.pt');obs=load(OUT/'decoded_actual.pt');truth=load(OUT/'replayed_truth.pt')
    v=sv['visible'][:,15:32];y=torch.cat([v[...,1512:1516],v[...,1522:1534]],-1).double()*9
    a=p['actions'][:,15:31];delta=y[:,1:]-y[:,:-1];root=obs['hud'][:,0].double()
    pos=truth['facts']['position'][:,15:32];sh=shift_truth(pos);tiles=v[...,:1071].reshape(200,17,63,17).argmax(-1)
    mobs=v[...,1071:1512].reshape(200,17,63,7).bool()[...,:3].clone();mobs[:,:,31]=False
    sleep=v[...,1520]>.5;bright=load(OLD/'targets.pt')['bright']
    exactrule=rule_move(tiles[:,:-1],mobs[:,:-1],sleep[:,:-1],a)
    assert torch.equal(exactrule,sh!=0),'Visible-rule mismatch: do not interpret imagined self-consistency'
    # Original sleep reader is deliberately reused, without fitting.
    import direct_coherence as C
    bank=load(BASE/'snap_bank_readers.pt');osleep=C._linear(bank['heads']['sleep'],p['tokens'][:,15:31,31].float(),True)[...,0]>.5
    actual_dec_rule=rule_move(obs['tile'][:,:-1],obs['mob']['real'][:,:-1],osleep,a)
    actual_delta=obs['hud'][:,1:].double()-obs['hud'][:,:-1].double()
    bydepth={};raw={};counter={};actions={};movement={};dangers={};reader={}
    coverage=dict(roots=200,episodes=len(set(r['episode_id']for r in p['roots'])),action_counts=torch.bincount(a.flatten(),minlength=17).tolist(),
        movement_attempts=int(((a>=1)&(a<=4)).sum()),moved=int((sh!=0).sum()),
        blocked=int((((a>=1)&(a<=4))&(sh==0)).sum()),bright=int(bright.sum()),
        counter_events={nm:dict(up=int((delta[...,j]>=.5).sum()),down=int((delta[...,j]<=-.5).sum()),
            up_episodes=int((delta[...,j]>=.5).any(-1).sum()),down_episodes=int((delta[...,j]<=-.5).any(-1).sum()))for j,nm in enumerate(COUNTERS)})
    flags=load(OUT/'state_flags.pt')['values']
    reader['movement']=dict(camera_accuracy=finite_mean(obs['shift']==sh),
        camera_moved_accuracy=finite_mean((obs['shift']==sh)[sh!=0]),
        camera_blocked_accuracy=finite_mean((obs['shift']==sh)[((a>=1)&(a<=4))&(sh==0)]),
        exact_visible_rule_accuracy=finite_mean(exactrule==(sh!=0)),decoded_scene_rule_accuracy=finite_mean(actual_dec_rule==(sh!=0)))
    for nm,mask in [('all',torch.ones(200,dtype=torch.bool)),('bright',bright),('dark',~bright)]:
        reader[nm]={c:dict(MAE=finite_mean((obs['hud'][mask,:,j]-y[mask,:,j]).abs()),
            up=event((actual_delta[mask,:,j]>=.5).double(),delta[mask,:,j]>=.5),
            down=event((actual_delta[mask,:,j]<=-.5).double(),delta[mask,:,j]<=-.5))for j,c in enumerate(COUNTERS)}
    def local_events(d):
        return dict(health_down=d[...,0]<=-.5,food_up=d[...,1]>=.5,drink_up=d[...,2]>=.5,
            energy_up=d[...,3]>=.5,inventory_gain=(d[...,4:]>=.5).any(-1),inventory_spend=(d[...,4:]<=-.5).any(-1))
    real_ev=local_events(delta);actual_ev=local_events(actual_delta)
    for name in (*NAMES,'copy_root'):
        z=load(OUT/f'decoded_{name}.pt')if name!='copy_root'else None
        x=z['hud'].double()if z else root[:,None,None,:].expand(-1,1,16,-1)
        prev=torch.cat([root[:,None,None].expand(-1,x.shape[1],1,-1),x[:,:,:-1]],2)
        d=x-prev;ev=local_events(d);raw[name]={};counter[name]={};actions[name]={}
        for H in HORIZONS:
            h=H-1;counter[name][str(H)]={}
            for j,c in enumerate(COUNTERS):
                e=(x[:,:,h,j].mean(1)-y[:,H,j]).abs();base=(root[:,j]-y[:,H,j]).abs()
                es=energy(x[:,:,h,j,None]/9,y[:,H,j,None]/9);ces=base/9
                key=f'{c}_MAE_H{H}';raw[name][key]=e;raw[name][f'{c}_ES_H{H}']=es
                row=dict(MAE=finite_mean(e),ES=finite_mean(es),MAE_minus_copy=summary(e-base),ES_minus_copy=summary(es-ces),
                    mean_change=finite_mean(x[:,:,h,j]-root[:,None,j]),real_mean_change=finite_mean(y[:,H,j]-y[:,0,j]),
                    true_change_roots=int(((y[:,H,j]-y[:,0,j]).abs()>=.5).sum()))
                for sg,sign in [('up',1),('down',-1)]:
                    pr=(sign*(x[:,:,h,j]-root[:,None,j])>=.5).double().mean(1);lab=sign*(y[:,H,j]-y[:,0,j])>=.5
                    row[sg]=event(pr,lab);row[sg]['unbiased_Brier']=finite_mean((pr-lab.double()).square()-pr*(1-pr)/(x.shape[1]-1))if x.shape[1]>1 else row[sg]['Brier']
                counter[name][str(H)][c]=row
        for k in ev:
            actions[name][k]={}
            for band,lo,hi in [('H1',0,1),('d2_4',1,4),('d5_8',4,8),('d9_16',8,16),('all',0,16)]:
                pp=ev[k][:,:,lo:hi].double().mean(1);lab=real_ev[k][:,lo:hi]
                actions[name][k][band]=event(pp,lab)
                actions[name][k][band]['actual_state_reader']=event(actual_ev[k][:,lo:hi].double(),lab)
            for act in (0,1,2,3,4,5,7,8,9,10,11,12,13,14,15,16):
                m=a==act;pp=ev[k].double().mean(1)
                if m.any():actions[name][k]['action_'+str(act)]=event(pp[m],real_ev[k][m])
        # Fresh-history comparisons already exist for four scalar counters only.
        if z:
            fresh=load(OLD/f'matched_{name}.pt')['arms']['teacher']['hud'].double();bydepth[name]={}
            for H in HORIZONS:
                bydepth[name][str(H)]={c:dict(recursive_MAE=finite_mean((x[:,:,H-1,j].mean(1)-y[:,H,j]).abs()),
                    fresh_history_MAE=finite_mean((fresh[:,:,H-1,j].mean(1)-y[:,H,j]).abs()),
                    local_copy_MAE=finite_mean((obs['hud'][:,H-1,j]-y[:,H,j]).abs()))for j,c in enumerate(COUNTERS[:4])}
            # Unconditional factual alignment is a forecasting diagnostic, not a physical-validity test.
            shift=z['shift'];M=x.shape[1];movement[name]={}
            prevtiles=torch.cat([obs['tile'][:,None,:1].expand(-1,M,-1,-1),z['tile'][:,:,:-1]],2)
            prevmob=torch.cat([obs['mob']['real'][:,None,:1].expand(-1,M,-1,-1,-1),z['mob']['real'][:,:,:-1]],2)
            psleep=torch.cat([flags['actual'][:,None,:1].expand(-1,M,-1),flags[name][:,:,:-1]],2)>.5
            imrule=rule_move(prevtiles,prevmob,psleep,a[:,None].expand(-1,M,-1))
            for band,lo,hi in [('H1',0,1),('d2_4',1,4),('d5_8',4,8),('d9_16',8,16),('all',0,16)]:
                mask=((a>=1)&(a<=4))[:,None].expand(-1,M,-1)[:,:,lo:hi];ss=shift[:,:,lo:hi];tr=sh[:,None,lo:hi].expand_as(ss)
                row={}
                for key,eligible,err in [('move_error',mask,ss!=tr),('missed_move',mask&(tr!=0),ss==0),('false_move',mask&(tr==0),ss!=0)]:
                    row[key]=ratios((eligible&err).sum((1,2))/M,eligible.sum((1,2))/M)
                expected=torch.tensor([0,3,4,1,2])[a[:,None,lo:hi].expand(-1,M,-1).clamp(max=4)]
                impossible=(ss!=0)&((~mask)|(ss!=expected))
                row['non_action_direction_scroll_rate']=finite_mean(impossible)
                rr=imrule[:,:,lo:hi]
                row['decoded_scene_rule_disagreement']=ratios(((ss!=0)!=rr).sum((1,2))/M,torch.full((200,),hi-lo))
                movement[name][band]=row
            movement[name]['camera_prefix_agreement']={str(H):finite_mean((shift[:,:,:H]==sh[:,None,:H]).all(-1))for H in HORIZONS}
            # Mob location/danger observable; no conditioning on matching cameras.
            dangers[name]={}
            for r,mo in z['mob'].items():
                dangers[name][r]={};adj=mo[...,ADJ,0].any(-1);trueadj=mobs[:,1:,ADJ,0].any(-1)
                for H in HORIZONS:
                    pr=adj[:,:,:H].any(-1).double().mean(1);yy=trueadj[:,:H].any(-1)
                    dangers[name][r][str(H)]=dict(any_adjacent=event(pr,yy),
                        adjacency_rate=finite_mean(adj[:,:,H-1]),true_adjacency_rate=finite_mean(trueadj[:,H-1]))
    contrasts={}
    for name in NAMES[1:]:
        contrasts[name+'_minus_D']={k:summary(raw[name][k]-raw[NAMES[0]][k])for k in raw[name]}
    sourcepaths=[HERE/'PROTOCOL.md',HERE/'common.py',Path(__file__),OUT/'decoded_actual.pt',OUT/'replayed_truth.pt',OUT/'state_flags.pt',BASE/'snap_visible.pt',BASE/'panel.pt',*[OUT/f'decoded_{n}.pt'for n in NAMES],*[OLD/f'matched_{n}.pt'for n in NAMES]]
    source=pins(sourcepaths)
    write(OUT/'diagnosis.json',dict(complete=True,cpu_only=True,coverage=coverage,reader_controls=reader,counters=counter,
        local_events=actions,fresh_vs_recursive=bydepth,movement=movement,danger=dangers,paired_PI_minus_D=contrasts,source_sha256=source))
    save(OUT/'per_root.pt',dict(metrics=raw,source_sha256=source))
    print(json.dumps(dict(complete=True,coverage=coverage,movement_reader=reader['movement'])),flush=True)
if __name__=='__main__':run()
