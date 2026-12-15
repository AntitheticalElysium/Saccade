"""Expected forecast scores over reused simulator-key extensions."""
from common import *
from analyse_cpu import shift_truth,ADJ
CELLS=[i for i in range(63)if i!=31]

def multies(x,y,finite=False):
    x=x.double();y=y.double();m=x.shape[1]
    cross=torch.cdist(x,y,compute_mode='donot_use_mm_for_euclid_dist').mean((1,2))
    if m>1:
        spread=torch.cdist(x,x,compute_mode='donot_use_mm_for_euclid_dist').sum((1,2))/(m*m if finite else m*(m-1))
    else:spread=0
    return (cross-.5*spread)/np.sqrt(x.shape[-1])

def events(x,root):
    # x [R,M,H,16], root exact/decoded [R,16].
    prev=torch.cat([root[:,None,None].expand(-1,x.shape[1],1,-1),x[:,:,:-1]],2)
    d=x-prev
    return dict(health_drop=d[...,0]<=-.5,food_gain=d[...,1]>=.5,drink_gain=d[...,2]>=.5,
        inventory_gain=(d[...,4:]>=.5).any(-1),inventory_spend=(d[...,4:]<=-.5).any(-1))

def forecast_event(p,y,m):
    p=p.double();q=y.double().mean(1)
    b=(p[:,None]-y.double()).square().mean(1)
    ub=b-p*(1-p)/(m-1)if m>1 else b
    return dict(predicted_probability=summary(p),simulator_probability=summary(q),
        predicted_minus_simulator=summary(p-q),expected_Brier=summary(b),unbiased_expected_Brier=summary(ub)),b

def shuffle(x):
    r,m,h=x.shape[:3];g=torch.Generator().manual_seed(2026101803)
    ix=torch.stack([torch.stack([torch.randperm(m,generator=g)for _ in range(h)],-1)for _ in range(r)])
    return x[torch.arange(r)[:,None,None],ix,torch.arange(h)[None,None,:]]

def run():
    torch.set_num_threads(4);f=load(OUT/'simulator_fan.pt');t=f['facts'];old=load(OLD/'targets.pt');observed=load(OUT/'decoded_actual.pt');root=observed['hud'][:,0]
    sv=load(BASE/'snap_visible.pt')['visible'][:,15];exactroot=torch.cat([sv[:,1512:1516],sv[:,1522:1534]],-1)*9
    rm=old['mob'][:,0];real_events=events(t['hud'],exactroot);real_events['zombie_adjacent']=t['mob'][...,ADJ,0].any(-1)
    real_shift=shift_truth(torch.cat([load(OUT/'replayed_truth.pt')['facts']['position'][:,None,15:16].expand(-1,32,-1,-1),t['position']],2).flatten(0,1)).reshape(200,32,16)
    summaryrows={};raw={};paths=[OUT/'simulator_fan.pt',OUT/'decoded_actual.pt',OUT/'replayed_truth.pt',OLD/'targets.pt',BASE/'snap_visible.pt']
    for name in (*NAMES,'copy_root','empty'):
        z=load(OUT/f'decoded_{name}.pt')if name in NAMES else None
        if z:paths.append(OUT/f'decoded_{name}.pt')
        x=z['hud'] if z else root[:,None,None].expand(-1,1,16,-1)
        ev=events(x,root);raw[name]={};result=dict(events={},counters={},mob={},movement={});M=x.shape[1]
        for k in real_events:
            if k=='zombie_adjacent':continue
            result['events'][k]={}
            for H in HORIZONS:
                pp=ev[k][:,:,:H].any(-1).double().mean(1);yy=real_events[k][:,:,:H].any(-1)
                result['events'][k][str(H)],v=forecast_event(pp,yy,M);raw[name][f'{k}_Brier_H{H}']=v
        for H in HORIZONS:
            result['counters'][str(H)]={}
            for j,c in enumerate(COUNTERS):
                px=x[:,:,H-1,j,None]/9;yy=t['hud'][:,:,H-1,j,None]/9
                es=multies(px,yy);raw[name][f'{c}_ES_H{H}']=es
                result['counters'][str(H)][c]=dict(ES=summary(es),
                    conditional_mean_absolute_error=summary((x[:,:,H-1,j].double().mean(1)-t['hud'][:,:,H-1,j].double().mean(1)).abs()))
        for reader in ('real','bank'):
            mo=z['mob'][reader][...,:3]if z else (observed['mob'][reader][:,0,None,None,:,:3].expand(-1,1,16,-1,-1)if name=='copy_root'else torch.zeros(200,1,16,63,3,dtype=torch.bool))
            result['mob'][reader]={};adj=mo[...,ADJ,0].any(-1)
            for H in HORIZONS:
                es=multies(mo[:,:,:H,CELLS].flatten(2),t['mob'][:,:,:H,CELLS].flatten(2))
                ep=multies(mo[:,:,H-1,CELLS].flatten(2),t['mob'][:,:,H-1,CELLS].flatten(2))
                raw[name][f'{reader}_mob_path_ES_H{H}']=es;raw[name][f'{reader}_mob_endpoint_ES_H{H}']=ep
                pp=adj[:,:,:H].any(-1).double().mean(1);yy=real_events['zombie_adjacent'][:,:,:H].any(-1)
                eventrow,bs=forecast_event(pp,yy,M);raw[name][f'{reader}_danger_Brier_H{H}']=bs
                result['mob'][reader][str(H)]=dict(path_ES=summary(es),endpoint_ES=summary(ep),any_zombie_adjacent=eventrow,
                    mean_zombie_count=float(mo[:,:,H-1,:,0].double().sum(-1).mean()),simulator_zombie_count=float(t['mob'][:,:,H-1,:,0].double().sum(-1).mean()),arrivals={})
                for j,c in enumerate(('zombie','cow','skeleton')):
                    absent=~rm[:,:,j].any(-1);p1=mo[:,:,H-1,:,j].any(-1).double().mean(1);q1=t['mob'][:,:,H-1,:,j].any(-1).double().mean(1)
                    result['mob'][reader][str(H)]['arrivals'][c]=dict(absent_roots=int(absent.sum()),predicted=summary(p1,absent),simulator=summary(q1,absent),difference=summary(p1-q1,absent))
            if z and M>1:
                xx=mo[:,:, :,CELLS];ss=shuffle(xx);assert torch.equal(xx.sum(1),ss.sum(1))
                native=multies(xx.flatten(2),t['mob'][:,:,:,CELLS].flatten(2),finite=True)
                shuffled=multies(ss.flatten(2),t['mob'][:,:,:,CELLS].flatten(2),finite=True)
                result['mob'][reader]['temporal_shuffle_minus_native_ES_H16']=summary(shuffled-native)
        if z:
            for H in HORIZONS:
                pp=(z['shift'][:,:,H-1]!=0).double().mean(1);yy=real_shift[:,:,H-1]!=0
                result['movement'][str(H)],_=forecast_event(pp,yy,M)
        summaryrows[name]=result
    comparisons={}
    for name in NAMES:
        for base in ('D_parent_ref','copy_root','empty'):
            if name==base:continue
            comparisons[name+'_minus_'+base]={k:summary(v-raw[base][k])for k,v in raw[name].items()if k in raw[base]}
    sources=pins([HERE/'PROTOCOL.md',HERE/'FAN_AMENDMENT.md',HERE/'common.py',Path(__file__),HERE/'analyse_cpu.py',*paths])
    write(OUT/'fan_scores.json',dict(complete=True,roots=200,simulator_branches_per_root=32,H1_all_fields_exact=f['H1_all_fields_exact'],
        root_copy_mob_and_HUD_use_same_frozen_reader=True,
        terminal_branches_by_H={str(H):int(t['dead'][:,:,:H].any(-1).sum())for H in HORIZONS},
        summary=summaryrows,paired_comparisons=comparisons,source_sha256=sources))
    save(OUT/'fan_per_root.pt',dict(values=raw,source_sha256=sources))
    print('fan scores complete',flush=True)
if __name__=='__main__':run()
