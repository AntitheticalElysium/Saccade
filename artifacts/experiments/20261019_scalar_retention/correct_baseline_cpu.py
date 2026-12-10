"""Algebra-only unpenalized-intercept correction; no learned reference refit."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
from common import *
DEST=OUT/'corrected_followthrough'

def run():
    settings();start=time.monotonic();d=load(OUT/'targets.pt');old=load(OUT/'reference/calibration.pt');ref=json.loads((OUT/'reference/result.json').read_text())
    assert all(sha(ROOT/p)==h for p,h in ref['source_sha256'].items())
    n=512;roots=d['roots'][:n];fit=old['fit'];cal=old['cal'];fold=torch.tensor([r['fold'] for r in roots]);half=torch.tensor([r['half'] for r in roots])
    fi=torch.where(fit)[0];ci=torch.where(cal)[0];y=d['y'][:n].float();pred0=torch.zeros_like(old['pred0'])
    def tape(rr,aa):return F.one_hot(torch.cat((aa[:,None],d['tail'][rr]),-1),17).double().flatten(1)
    for f in range(4):
        tr=fi[fold[fi]!=f] if f<3 else fi;te=fi[fold[fi]==f] if f<3 else ci
        rr=tr.repeat_interleave(17);aa=torch.arange(17).repeat(len(tr));X=tape(rr,aa);Y=y[rr,aa].flatten(1).double()
        xm=X.mean(0);ym=Y.mean(0);xc=X-xm;yc=Y-ym
        coef=torch.linalg.solve(xc.T@xc+.01*len(xc)*torch.eye(X.shape[1],dtype=torch.float64),xc.T@yc)
        for ids in te.split(16):
            rr=ids.repeat_interleave(17);aa=torch.arange(17).repeat(len(ids))
            pred0[ids]=((tape(rr,aa)-xm)@coef+ym).float().reshape(len(ids),17,5,81,48).half()
        del X,Y,xc,yc,coef
    # Same fixed bootstrap/qualification recipe; only baseline's intercept algebra changes.
    groups={}
    for i,r in enumerate(ci.tolist()):groups.setdefault(roots[r]['episode_id'],[]).append(i)
    diff=((pred0[ci].float()-y[ci]).square()-(old['pred_full'][ci].float()-y[ci]).square()).mean(1)
    de=torch.stack([diff[ix].mean(0) for ix in groups.values()]);skill=de.mean(0)
    se=de.std(0,unbiased=True)/(len(de)**.5);scale=se.clamp_min(1e-9);g=torch.Generator().manual_seed(SEED+5)
    counts=torch.stack([torch.bincount(torch.randint(len(de),(len(de),),generator=g),minlength=len(de)).float()/len(de) for _ in range(500)])
    db=(counts@de.flatten(1)).reshape(500,5,81,48)-skill
    q=float(torch.quantile((db/scale).flatten(1).amax(1),.95));lower=skill-q*scale
    h=[diff[half[ci]==k].mean(0) for k in (0,1)]
    support=(lower>0)&(h[0]>0)&(h[1]>0)&(skill>=.05*old['V'])
    assert all(k>0 for k in support.flatten(1).sum(-1))
    mu=y[fi].mean((0,1));sigma=old['V'].sqrt()
    src=pins([Path(__file__),HERE/'CORRECTION_03.md',HERE/'FOLLOWTHROUGH_PROTOCOL.md',HERE/'common.py',OUT/'targets.pt',OUT/'reference/calibration.pt',OUT/'reference/result.json'])
    save(DEST/'calibration.pt',dict(support=support,skill=skill,skill_lower=lower,V=old['V'],pred0=pred0,
        pred_full=old['pred_full'],pred_latest=old['pred_latest'],fit=fit,cal=cal,mean=mu,scale=sigma,source_sha256=src))
    selected={}
    for j in (7773,3872):
        t,p,f=j//3888,(j%3888)//48,j%48
        selected[str(j)]=dict(old_skill=float(old['skill'][t,p,f]),corrected_skill=float(skill[t,p,f]),
            old_qualified=bool(old['support'][t,p,f]),corrected_qualified=bool(support[t,p,f]))
    result=dict(complete=True,learned_reference_updates=0,old_qualified=int(old['support'].sum()),qualified_total=int(support.sum()),
        qualified_by_type=support.flatten(1).sum(-1).tolist(),selected_functions=selected,seconds=time.monotonic()-start,
        baseline='Centered action-tape ridge, unpenalized target mean; same folds/.01 ridge, no model search',source_sha256=src)
    write(DEST/'calibration.json',result);log(stage='baseline_corrected',**{k:v for k,v in result.items() if k!='source_sha256'})
    assert not torch.cuda.is_initialized()
if __name__=='__main__':run()
