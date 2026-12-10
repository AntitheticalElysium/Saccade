"""Shared paths/metadata/choice statistics for the fixed existing-candidate assay."""
from pathlib import Path
import hashlib,json,sys
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[3]
HERE=Path(__file__).resolve().parent
OUT=ROOT/'artifacts/eda/candidate_evaluation_v1'
for path in ('20261012_oracle','20261015_whiteboard','20260927_levers'):
    sys.path.insert(0,str(ROOT/'artifacts/experiments'/path))
NAMES=('D_parent_ref','ic_s1','ic_s2','pi_s1','pi_s2')
K=(1,2,3,4,6,8,12,16)

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()

def write(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n');tmp.replace(path)

def load(path):return torch.load(path,map_location='cpu',weights_only=False)

def choices(risk,bc,prefer_bc=True):
    risk=np.asarray(risk,dtype=np.float64);bc=np.asarray(bc,dtype=int)
    assert risk.ndim==2 and risk.shape[1]==17 and np.isfinite(risk).all()
    mask=risk==risk.min(1,keepdims=True);pr=mask/mask.sum(1,keepdims=True)
    if prefer_bc:
        keep=mask[np.arange(len(bc)),bc];pr[keep]=0;pr[np.flatnonzero(keep),bc[keep]]=1
    return pr

def cluster_ci(diff,seeds,draws=4000):
    diff=np.asarray(diff,dtype=np.float64);seeds=np.asarray(seeds);ok=np.isfinite(diff)
    diff,seeds=diff[ok],seeds[ok];u,ix=np.unique(seeds,return_inverse=True)
    sums=np.bincount(ix,weights=diff);n=np.bincount(ix)
    rng=np.random.default_rng(2026101801);take=rng.integers(len(u),size=(draws,len(u)))
    vals=sums[take].sum(1)/n[take].sum(1)
    return dict(mean=float(diff.mean()),low=float(np.quantile(vals,.025)),high=float(np.quantile(vals,.975)),roots=len(diff),episodes=len(u),estimand='root-weighted mean; episode-cluster bootstrap')

def summarize(risk,roots):
    risk=np.asarray(risk);bc=roots['bc'].numpy();P=roots['Pfull'].numpy();seeds=roots['seeds'].numpy()
    pr=choices(risk,bc);plain=choices(risk,bc,False);n=len(pr)
    base=1-P[np.arange(n),bc,15]
    selected=1-(pr*P[:,:,15]).sum(1)
    chosenBC=pr[np.arange(n),bc]
    out=dict(expected_safe=float(selected.mean()),difference_vs_BC=cluster_ci(selected-base,seeds),
        override_fraction=float((1-chosenBC).mean()),sleep_selected=float(pr[:,6].mean()),
        plain_argmin_expected_safe=float((1-(plain*P[:,:,15]).sum(1)).mean()),
        oracle_regret=float(((pr*P[:,:,15]).sum(1)-P[:,:,15].min(1)).mean()),
        selected_outcomes={str(h):float((1-(pr*P[:,:,h-1]).sum(1)).mean()) for h in (1,4,8,16)})
    auc=[]
    for r,p in zip(risk[:,:5],P[:,:5,15]):
        comp=p[:,None]>p[None,:]
        vals=(r[:,None]>r[None,:])+.5*(r[:,None]==r[None,:])
        auc.append(float(vals[comp].mean()) if comp.any() else np.nan)
    out['escape_AUC_mean_root']=float(np.nanmean(auc))
    return out,dict(selected_safe=torch.from_numpy(selected),probabilities=torch.from_numpy(pr),bc_safe=torch.from_numpy(base))

def prepare():
    import dv16 as DV
    OUT.mkdir(parents=True,exist_ok=True)
    dest=OUT/'roots.pt'
    if dest.exists():return load(dest)
    selected,_=DV.load_roots();wanted={(r['seed'],r['step']) for r in selected};extra={};source={}
    for p in sorted(DV.DEV.glob('seed-*.pt')):
        for r in load(p):
            key=(int(r['seed']),int(r['step']))
            if key in wanted:
                extra[key]=(int(r['bc_action']),r['p_dead_by']['recorded'].float());source[str(p.relative_to(ROOT))]=sha(p)
    bc=[];full=[]
    for r in selected:
        b,p=extra[(r['seed'],r['step'])];assert torch.equal(p[:,[0,3,15]],r['P']);bc.append(b);full.append(p)
    roots=dict(rows=selected,bc=torch.tensor(bc),Pfull=torch.stack(full),
        seeds=torch.tensor([r['seed'] for r in selected]),steps=torch.tensor([r['step'] for r in selected]),source_sha256=source)
    assert len(selected)==200 and len(extra)==200
    torch.save(roots,dest)
    write(OUT/'root_manifest.json',dict(roots=len(selected),episodes=len(set(roots['seeds'].tolist())),
        ids=[[r['seed'],r['step']] for r in selected],source_sha256=source,roots_sha256=sha(dest),protocol_sha256=sha(HERE/'PROTOCOL.md')))
    return roots

def native_summary(roots):
    base=1-roots['Pfull'][torch.arange(200),roots['bc'],15]
    summary={'BC':dict(expected_safe=float(base.mean()),roots=200,episodes=len(set(roots['seeds'].tolist())))}
    for name in NAMES:
        p=ROOT/f'artifacts/eda/whiteboard/dv16_{name}.pt';rows=load(p)
        assert len(rows)==200
        for key in ('HD','HL'):
            r=torch.stack([x[key] for x in rows]);res,details=summarize(r,roots)
            summary[name+'_'+key]=res
            torch.save(dict(risk=r,**details,source_sha256=sha(p)),OUT/f'{name}_{key}_reused.pt')
    write(OUT/'native_vs_BC.json',summary)
    return summary

if __name__=='__main__':
    torch.set_num_threads(4)
    z=native_summary(prepare())
    print(json.dumps({name:{k:v for k,v in result.items() if k in ('expected_safe','difference_vs_BC','override_fraction')} for name,result in z.items()}))
