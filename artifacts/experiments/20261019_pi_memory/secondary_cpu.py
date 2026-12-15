"""Complete registered path/danger/cohort/readout checks from saved predictions only."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
from common import *
import importlib.util
sp=importlib.util.spec_from_file_location('memory_primary_scores',HERE/'score_cpu.py');S=importlib.util.module_from_spec(sp);sp.loader.exec_module(S)
ADJ=[22,30,32,40]

def fan_energy(x,y):
    x=x.double();y=y.double();m=x.shape[1]
    spread=torch.cdist(x,x,compute_mode='donot_use_mm_for_euclid_dist').sum((1,2))/(m*(m-1))
    return (torch.cdist(x,y,compute_mode='donot_use_mm_for_euclid_dist').mean((1,2))-.5*spread)/np.sqrt(x.shape[-1])
def risk_brier(p,truth,m):
    p=p.double();return ((p[:,None]-truth.double()).square().mean(1)-p*(1-p)/(m-1))
def paired_ranks(a,b,y,mask):
    # Preserve episode sampling even for ragged phase strata.
    g=np.random.default_rng(2026101901);values=[]
    def score(x,t,m):return S.M.discrimination(x[m][None],t[m][None])
    aa=score(a,y,mask);bb=score(b,y,mask)
    if aa['AUROC'] is None or bb['AUROC'] is None:return dict(AUROC=None,AP=None,valid_bootstraps=0)
    for _ in range(4000):
        ix=torch.from_numpy(g.integers(len(y),size=len(y)));u=score(a[ix],y[ix],mask[ix]);v=score(b[ix],y[ix],mask[ix])
        if u['AUROC'] is not None and v['AUROC'] is not None:values.append([u['AUROC']-v['AUROC'],u['AP']-v['AP']])
    q=np.asarray(values);return {k:dict(mean=aa[k]-bb[k],low=float(np.quantile(q[:,j],.025)),high=float(np.quantile(q[:,j],.975)),valid_bootstraps=len(q)) for j,k in enumerate(('AUROC','AP'))}

def run():
    torch.set_num_threads(4);assert json.loads((OUT/'scores.json').read_text())['complete'] and json.loads((OUT/'belief_scores.json').read_text())['complete']
    tt=load(OUT/'evaluation/frames_truth.pt');facts=tt['facts'];R=len(tt['indices']);fanpath=DIAG/'simulator_fan.pt';fan=load(fanpath)['facts']
    fm=fan['mob'][tt['indices']].bool().clone();fm[:,:,:,31]=False;fh=fan['hud'][tt['indices']].double();fd=fan['dead'][tt['indices']].bool()
    truthrow=load(OUT/'score_rows.pt');masks=truthrow['retrieval_masks'];dpos=facts['position'][:,63:79]-facts['position'][:,62:78];shift=torch.full((R,16),-1,dtype=torch.long)
    for j,p in enumerate(S.scroll.SHIFTS):shift[(dpos==torch.tensor(p)).all(-1)]=j
    assert bool((shift>=0).all());v=facts['visible'];ter=v[:,63:79,:1071].reshape(R,16,63,17).argmax(-1)
    matched=ROOT/'artifacts/eda/world_candidate_assessment_v1/targets.pt';testpath=BASE/'learned_innovation/eval_u3000_h01/analysis_contract.json';test=set(json.loads(testpath.read_text())['TEST'])
    cohorts=dict(all=torch.ones(R,dtype=torch.bool),bright=load(matched)['bright'][tt['indices']].bool(),reader_TEST=torch.tensor([r['episode_id'] in test for r in tt['roots']]))
    report=dict(complete=False,cohorts={k:int(m.sum()) for k,m in cohorts.items()},models={},copy_baselines={},retrieval_contrasts={},belief_contrasts={})
    sources=pins([Path(__file__),HERE/'SECONDARY_SCORING_NOTE.md',HERE/'score_cpu.py',OUT/'scores.json',OUT/'score_rows.pt',OUT/'evaluation/frames_truth.pt',fanpath,matched,testpath,OUT/'belief_scores.json',OUT/'belief_score_rows.pt'])
    native={}
    for path in sorted((OUT/'evaluation').glob('*_s*_u*.pt')):
        z=load(path);assert z['complete'];sources.update(pins([path]));native[path.stem]=z;model={}
        exact_h0=v[:,62,1512].double()*9;h0=z['real']['hud'][:,0,0].double()
        for cap,arms in z['results'].items():
            a=arms['recursive'];row={}
            for H in (1,4,8,16):
                block=dict(cohorts={},terminal_branch_fraction=float(fd[:,:,H-1].double().mean()),roots_all_forks_alive=int((~fd[:,:,H-1].any(1)).sum()))
                hp=(a['hud'][:,:,:H,0].double()<h0[:,None,None]-.5).any(2).double().mean(1);hy=(fh[:,:,:H,0]<exact_h0[:,None,None]-.5).any(2);he=risk_brier(hp,hy,z['M'])
                for ck,cm in cohorts.items():
                    cr=dict(episodes=int(cm.sum()),health_drop_probability=float(hp[cm].mean()),health_drop_truth=float(hy[cm].double().mean()),health_drop_Brier=boot(he[cm]),mob={})
                    for reader in ('bank','real'):
                        x=a['mob'][reader][:,:,:H].double().flatten(2);y=fm[:,:,:H].double().flatten(2);es=fan_energy(x,y)
                        adj=a['mob'][reader][:,:,:H,ADJ,0].any(3).any(2).double().mean(1);ya=fm[:,:,:H,ADJ,0].any(3).any(2);be=risk_brier(adj,ya,z['M'])
                        alive=cm&~fd[:,:,H-1].any(1)
                        cr['mob'][reader]=dict(path_ES=boot(es[cm]),adjacent_zombie_probability=float(adj[cm].mean()),adjacent_zombie_truth=float(ya[cm].double().mean()),
                            adjacency_Brier=boot(be[cm]),all_forks_alive_path_ES=boot(es[alive]) if bool(alive.any()) else None)
                    block['cohorts'][ck]=cr
                row[str(H)]=block
            model[cap]=row
        report['models'][path.stem]=model
    # Deterministic root-copy baselines, using the same frozen reader on the real root.
    ref=next(iter(native.values()))
    for H in (1,4,8,16):
        row={}
        for reader in ('bank','real'):
            root=ref['real']['mob'][reader][:,0].double();x=root[:,None,None].expand(-1,8,H,-1,-1).flatten(2);y=fm[:,:,:H].double().flatten(2);es=fan_energy(x,y)
            adj=root[:,ADJ,0].any(1).double();ya=fm[:,:,:H,ADJ,0].any(3).any(2);err=(adj[:,None]-ya.double()).square().mean(1)
            row[reader]=dict(path_ES=boot(es),adjacency_Brier=boot(err))
        report['copy_baselines'][str(H)]=row
    # Retrieval comparisons use common camera-correct cells, rather than differently selected subsets per arm.
    for seed in (1,2):
        ln=f'long63_s{seed}_u3000';sn=f'short15_s{seed}_u3000';comp={}
        for name,cap in ((sn,'15'),(ln,'15')):
            cr={}
            for q in ('teacher','recursive'):
                a=native[ln]['results']['63'][q];b=native[name]['results'][cap][q];gooda=(a['tile']==ter[:,None]).double();goodb=(b['tile']==ter[:,None]).double()
                ca=a['shift']==shift[:,None];cb=b['shift']==shift[:,None]
                if q=='recursive':ca=ca.long().cumprod(2).bool();cb=cb.long().cumprod(2).bool()
                common=(ca&cb).double();rr={}
                for sub,mask in masks.items():
                    diff=(gooda-goodb).mean(1);cnum=((gooda-goodb)*common[...,None]).mean(1);den=mask.double()*common.mean(1)[...,None]
                    rr[sub]=dict(unconditioned_accuracy_difference=S.ratio((diff*mask).flatten(1).sum(1),mask.flatten(1).sum(1)),
                        common_camera_accuracy_difference=S.ratio((cnum*mask).flatten(1).sum(1),den.flatten(1).sum(1)),common_camera_cell_mass=float(den.sum()))
                cr[q]=rr
            comp[f'long63_minus_{name}_cap{cap}']=cr
        report['retrieval_contrasts'][str(seed)]=comp
    br=load(OUT/'belief_score_rows.pt');dy=br['truth_delta'];phase=load(OUT/'evaluation/phase_rows.pt')['rows'];sources.update(pins([OUT/'evaluation/phase_rows.pt']))
    for seed in (1,2):
        ln=f'long63_s{seed}';sn=f'short15_s{seed}';comp={}
        for name,cap in ((sn,'15'),(ln,'15'),(f'parent_s{seed}','63')):
            a=br['delta'][ln]['63'];b=br['delta'][name][cap];rr={}
            for j,counter in ((1,'food'),(2,'drink')):
                pp=phase[counter];strata=dict(all=torch.ones(R,16,dtype=torch.bool),ordinary_newly_identified=pp['ordinary']&pp['long']&~pp['short'])
                rr[counter]={}
                for sub,mask in strata.items():
                    err=(a[...,j]-dy[...,j]).square()-(b[...,j]-dy[...,j]).square()
                    rr[counter][sub]=dict(ranks=paired_ranks(-a[...,j],-b[...,j],dy[...,j]<=-.5,mask),MSE_difference=S.ratio((err*mask).sum(1),mask.sum(1)),
                        positive_transitions=int(((dy[...,j]<=-.5)&mask).sum()),positive_episodes=int(((dy[...,j]<=-.5)&mask).any(1).sum()))
            comp[f'long63_minus_{name}_cap{cap}']=rr
        report['belief_contrasts'][str(seed)]=comp
    report.update(complete=len(native)==6,source_sha256=sources);write(OUT/'secondary_scores.json',report)
    print(json.dumps(dict(complete=report['complete'],cohorts=report['cohorts'],models=len(native))),flush=True);assert not torch.cuda.is_initialized()
if __name__=='__main__':run()
