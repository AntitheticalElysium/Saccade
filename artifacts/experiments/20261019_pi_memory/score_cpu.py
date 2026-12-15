"""Fixed native-consequence, stochastic and world-addressed retrieval measurements."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
from common import *
sys.path.insert(0,str(ROOT/'artifacts/experiments/20261019_pi_failure_localization'))
import importlib.util
sp=importlib.util.spec_from_file_location('localization_metrics',ROOT/'artifacts/experiments/20261019_pi_failure_localization/score_cpu.py')
M=importlib.util.module_from_spec(sp);sp.loader.exec_module(M)
import scroll

def ratio(num,den):
    n=num.double().numpy();d=den.double().numpy();g=np.random.default_rng(2026101901);ix=g.integers(len(n),size=(4000,len(n)))
    dd=d[ix].sum(-1);v=n[ix].sum(-1)[dd>0]/dd[dd>0]
    return dict(n=int(d.sum()),episodes=int((d>0).sum()),mean=float(n.sum()/d.sum()) if d.sum() else None,
        low=float(np.quantile(v,.025)) if len(v) else None,high=float(np.quantile(v,.975)) if len(v) else None)

def retrieval_masks(facts):
    v=facts['visible'];ter=v[...,:1071].reshape(len(v),79,63,17).argmax(-1);pos=facts['position'];masks={k:torch.zeros(len(v),16,63,dtype=torch.bool) for k in ('older','recent','never')}
    unchanged=0
    for i in range(len(v)):
        for k in range(16):
            end=63+k;low=k;nextpos=pos[i,end];current=pos[i,end-1]
            for cell in range(63):
                if cell==31:continue
                r,c=divmod(cell,9);worldpos=nextpos+torch.tensor([r-3,c-4]);here=worldpos-current+torch.tensor([3,4])
                if bool(((here>=0)&(here<torch.tensor([7,9]))).all()):continue
                last=None
                for t in range(end-1,low-1,-1):
                    loc=worldpos-pos[i,t]+torch.tensor([3,4])
                    if not bool(((loc>=0)&(loc<torch.tensor([7,9]))).all()):continue
                    j=int(loc[0])*9+int(loc[1])
                    if j==31:continue
                    last=(t,int(ter[i,t,j]));break
                if last is None:masks['never'][i,k,cell]=True
                elif last[1]==int(ter[i,end,cell]):
                    masks['older' if last[0]<end-15 else 'recent'][i,k,cell]=True;unchanged+=1
    return ter[:,63:79],masks

def rank_pair(x,y,truth):
    g=np.random.default_rng(2026101901);a=x.double().numpy();b=y.double().numpy();t=truth.bool().numpy();diff=[]
    for _ in range(4000):
        ix=g.integers(len(t),size=len(t));q=M.discrimination(torch.from_numpy(a[ix]),torch.from_numpy(t[ix]));r=M.discrimination(torch.from_numpy(b[ix]),torch.from_numpy(t[ix]))
        if q['AUROC'] is not None and r['AUROC'] is not None:diff.append([q['AUROC']-r['AUROC'],q['AP']-r['AP']])
    z=np.asarray(diff);return {k:dict(mean=M.discrimination(x,truth)[k]-M.discrimination(y,truth)[k],low=float(np.quantile(z[:,j],.025)),high=float(np.quantile(z[:,j],.975)),valid_bootstraps=len(z)) for j,k in enumerate(('AUROC','AP'))}

def run():
    torch.set_num_threads(4);tt=load(OUT/'evaluation/frames_truth.pt');v=tt['facts']['visible'].double();R=len(v)
    hud=torch.cat([v[...,1512:1516],v[...,1522:1534]],-1)*9;current=hud[:,62:78];future=hud[:,63:79];delta=future-current
    # Use established exact panel layout ordering on the unchanged 32-frame overlap, rather than assuming channel order.
    panel=load(BASE/'panel.pt');truth_mob=panel['layouts'][tt['indices'],16:32,:,:3].bool().clone();truth_mob[:,:,31]=False
    ter,masks=retrieval_masks(tt['facts']);dpos=tt['facts']['position'][:,63:79]-tt['facts']['position'][:,62:78]
    shifts=torch.full((R,16),-1,dtype=torch.long)
    for j,s in enumerate(scroll.SHIFTS):shifts[(dpos==torch.tensor(s)).all(-1)]=j
    assert bool((shifts>=0).all())
    fan=load(DIAG/'simulator_fan.pt')['facts'];fanmob=fan['mob'][tt['indices']].clone();fanmob[:,:,:,31]=False
    sources=pins([Path(__file__),Path(M.__file__),HERE/'common.py',HERE/'PROTOCOL.md',HERE/'TARGET_SAMPLING_AMENDMENT.md',
        OUT/'evaluation/frames_truth.pt',BASE/'panel.pt',DIAG/'simulator_fan.pt'])
    out=dict(complete=False,episodes=R,local_transitions=R*16,events={k:int((delta[...,j]<=-.5).sum()) for j,k in enumerate(('health','food','drink','energy'))},
        zero_change_MSE={k:float(delta[...,j].square().mean()) for j,k in enumerate(('health','food','drink','energy'))},
        retrieval_strata={q:dict(cells=int(x.sum()),episodes=int(x.flatten(1).any(-1).sum())) for q,x in masks.items()},models={},source_sha256=sources)
    rows={}
    for path in sorted((OUT/'evaluation').glob('*_s*_u*.pt')):
        z=load(path);assert z['complete'] and z['world_digest_before']==z['world_digest_after'];name=path.stem;sources.update(pins([path]));out['models'][name]={};rows[name]={}
        for cap,arms in z['results'].items():
            out['models'][name][cap]={};rows[name][cap]={}
            for q,a in arms.items():
                pred=a['hud'].double();mean=pred.mean(1);prev=(current if q=='teacher' else torch.cat([hud[:,62,None,None].expand(-1,z['M'],1,-1),pred[:,:,:-1]],2).mean(1))
                inc=mean-prev;row=dict(events={k:M.discrimination(-inc[...,j],delta[...,j]<=-.5) for j,k in enumerate(('health','food','drink','energy'))},horizons={},retrieval={})
                raw=dict(increment=inc,delta_MSE=(inc-delta).square().mean(1),endpoint_MSE=(mean-future).square(),mob_ES={})
                for h in (1,4,8,16):
                    rr=dict(counters={},mob={},camera_accuracy=float((a['shift'][:,:,h-1]==shifts[:,None,h-1]).double().mean()))
                    for j,c in enumerate(('health','food','drink','energy')):rr['counters'][c]=dict(MAE=float((mean[:,h-1,j]-future[:,h-1,j]).abs().mean()),MSE=float((mean[:,h-1,j]-future[:,h-1,j]).square().mean()),
                        increment_MSE=float((inc[:,h-1,j]-delta[:,h-1,j]).square().mean()),increment_mean=float(inc[:,h-1,j].mean()),real_increment_mean=float(delta[:,h-1,j].mean()))
                    for reader in ('bank','real'):
                        x=a['mob'][reader][:,:,h-1].double().flatten(-2);y=truth_mob[:,h-1].double().flatten(-2);es=M.energy(x,y);raw['mob_ES'][f'{reader}_{h}']=es
                        # Average over all opened exact simulator branches, at the same root/actions, for recursive scores.
                        fany=fanmob[:,:,h-1].double().flatten(-2);spread=torch.cdist(x,x).sum((1,2))/(z['M']*(z['M']-1))
                        fanes=(torch.cdist(x,fany).mean((1,2))-.5*spread)/np.sqrt(x.shape[-1]) if q=='recursive' or h==1 else None
                        rr['mob'][reader]=dict(occupancy_ES=float(es.mean()),simulator_fan_ES=float(fanes.mean()) if fanes is not None else None,
                            predicted_counts=a['mob'][reader][:,:,h-1].sum(-2).double().mean((0,1)).tolist(),real_counts=truth_mob[:,h-1].sum(-2).double().mean(0).tolist())
                    row['horizons'][str(h)]=rr
                for sub,mask in masks.items():
                    good=(a['tile']==ter[:,None]).double().mean(1);ceiling=(z['real']['tile'][:,1:]==ter).double()
                    cam_samples=(a['shift']==shifts[:,None])
                    if q=='recursive':cam_samples=cam_samples.long().cumprod(-1).bool()
                    cam=cam_samples.double().mean(1)
                    joint_good=((a['tile']==ter[:,None])&cam_samples[...,None]).double().mean(1)
                    row['retrieval'][sub]=dict(accuracy=ratio((good*mask).flatten(1).sum(-1),mask.flatten(1).sum(-1)),
                        real_reader_accuracy=ratio((ceiling*mask).flatten(1).sum(-1),mask.flatten(1).sum(-1)),
                        correct_camera_accuracy=ratio((joint_good*mask).flatten(1).sum(-1),(mask*cam[...,None]).flatten(1).sum(-1)))
                out['models'][name][cap][q]=row;rows[name][cap][q]=raw
    out['contrasts']={}
    for s in (1,2):
        long=f'long63_s{s}_u3000';short=f'short15_s{s}_u3000'
        if long not in rows or short not in rows:continue
        cc={}
        for other,cap in ((short,'15'),(long,'15')):
            pair={}
            for q in ('teacher','recursive'):
                a=rows[long]['63'][q];b=rows[other][cap][q];pair[q]=dict(drink_rank=rank_pair(-a['increment'][...,2],-b['increment'][...,2],delta[...,2]<=-.5),
                    drink_increment_MSE=boot(a['delta_MSE'][:,2]-b['delta_MSE'][:,2]),health_increment_MSE=boot(a['delta_MSE'][:,0]-b['delta_MSE'][:,0]),
                    H16_mob_bank_ES=boot(a['mob_ES']['bank_16']-b['mob_ES']['bank_16']),H16_mob_real_ES=boot(a['mob_ES']['real_16']-b['mob_ES']['real_16']))
            cc[f'long63_minus_{other}_cap{cap}']=pair
        out['contrasts'][str(s)]=cc
    out['complete']=len(out['models'])==6;write(OUT/'scores.json',out);save(OUT/'score_rows.pt',dict(rows=rows,truth_delta=delta,retrieval_masks=masks,source_sha256=sources))
    print(json.dumps(dict(complete=out['complete'],models=list(out['models']),retrieval=out['retrieval_strata'],events=out['events'])),flush=True)
if __name__=='__main__':run()
