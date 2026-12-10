"""Bounded TRAIN-only reference, spectrum and cost audit; no world training."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['OMP_NUM_THREADS']='2'
os.environ['OPENBLAS_NUM_THREADS']='2'
import hashlib,json,time,statistics
from pathlib import Path
import torch
from torch.nn import functional as F
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as stream:
        for chunk in iter(lambda:stream.read(8<<20),b''):h.update(chunk)
    return h.hexdigest()
def load(p):return torch.load(p,map_location='cpu',weights_only=False,mmap=True)
def summary(x):
    x=torch.as_tensor(x).double().flatten();x=x[torch.isfinite(x)]
    if not len(x):return None
    return dict(n=len(x),min=float(x.min()),median=float(x.median()),mean=float(x.mean()),max=float(x.max()))
def matrix(e,w=None):
    e=e.double().transpose(0,1)
    if w is None:return e.transpose(-1,-2)@e/e.shape[1]
    w=w.double();return e.transpose(-1,-2)@(e*w[None,:,None])/w.sum()
def timed(fn,n=3):
    values=[];result=None
    for _ in range(n):
        start=time.perf_counter();result=fn();values.append(time.perf_counter()-start)
    return result,dict(median_seconds=statistics.median(values),repeats=n,all_seconds=values)
def metric(S,D,floor):
    ev,V=torch.linalg.eigh(S)
    mask=ev>ev[:,-1:].clamp_min(1e-12)*floor
    out=[]
    for q in range(len(S)):
        if not bool(mask[q].any()):continue
        W=V[q,:,mask[q]]/ev[q,mask[q]].sqrt()
        M=W.T@D[q]@W;M=.5*(M+M.T)
        val,vec=torch.linalg.eigh(M)
        out.append((float(val[-1]),q,W@vec[:,-1]))
    return max(out,key=lambda x:x[0]) if out else None

def run():
    torch.set_num_threads(2);start=time.perf_counter();torch.manual_seed(2026101910)
    native=ROOT/'artifacts/eda/mechanistic_spatial_audit_v1/native_features.pt'
    idpath=native.with_name('native_ids.json');ids=json.loads(idpath.read_text())['train']
    raw=load(native)['train'];z=raw['raw'].float();actions=raw['actions'].long()
    episodes=[x['episode'] for x in ids];unique=sorted(set(episodes));assert len(z)==285 and len(unique)==279
    index=torch.tensor([unique.index(e) for e in episodes]);g=torch.Generator().manual_seed(2026101910)
    order=torch.randperm(len(unique),generator=g);fold_of=torch.empty(len(unique),dtype=torch.long)
    fold_of[order]=torch.arange(len(unique))%3;fold=fold_of[index]
    old=ROOT/'artifacts/experiments/20261019_d4mj_objective_design/geometry_results.json'
    bandwidth=json.loads(old.read_text())['bandwidth_train_only']
    g=torch.Generator().manual_seed(2026101907)
    # Match the previous audit's RNG stream after its calibration draws.
    torch.randint(285,(2048,),generator=g);torch.randint(1,285,(2048,),generator=g);torch.randint(81,(2048,),generator=g)
    W=torch.randn(3,192,64,generator=g)/torch.tensor([bandwidth/8,bandwidth/2,2*bandwidth])[:,None,None]
    phase=2*torch.pi*torch.rand(3,64,generator=g)
    def phi(x):return (torch.cos(torch.einsum('...d,sdk->...sk',x,W)+phase)*(2/192)**.5).flatten(-2)
    Y=phi(z[:,3]);copy=phi(z[:,2]);X=z[:,:3].flatten(1)
    A=F.one_hot(actions[:,2],17).float();P=F.one_hot(actions[:,:2],17).float().flatten(1)/(2**.5)
    pred0=torch.zeros_like(Y);predref=torch.zeros_like(Y);fold_times=[]
    began=time.perf_counter()
    for f in range(3):
        t=time.perf_counter();fit=fold!=f;test=~fit
        xm=X[fit].mean(0);xx=X[fit]-xm;xt=X[test]-xm
        scale=xx.square().sum(1).mean();G=xx@xx.T/scale;Gt=xt@xx.T/scale
        H=G+P[fit]@P[fit].T;Ht=Gt+P[test]@P[fit].T
        aa=A[fit]@A[fit].T;aat=A[test]@A[fit].T
        K0=1+aa;Kt0=1+aat
        K=H*(1+17*aa)+aa+1;Kt=Ht*(1+17*aat)+aat+1
        mean=Y[fit].mean(0);target=(Y[fit]-mean).flatten(1)
        for kernel,k_test,out in ((K0,Kt0,pred0),(K,Kt,predref)):
            L=torch.linalg.cholesky(kernel+.01*int(fit.sum())*torch.eye(int(fit.sum())))
            coeff=torch.cholesky_solve(target,L)
            out[test]=(k_test@coeff).reshape(-1,81,192)+mean
        fold_times.append(dict(fold=f,fit_roots=int(fit.sum()),test_roots=int(test.sum()),seconds=time.perf_counter()-t))
    ref_time=time.perf_counter()-began
    e0=pred0-Y;er=predref-Y;ec=copy-Y
    C0=matrix(e0);Cr=matrix(er);Cc=matrix(ec);S=C0-Cr;D=Cc-Cr
    spectrum=torch.linalg.eigvalsh(S);trace=S.diagonal(dim1=-1,dim2=-2).sum(-1)
    precision=S.diagonal(dim1=-1,dim2=-2)
    # Cost measurements use actual cached errors, not random matrices.
    def full32():
        x=er.transpose(0,1);return x.transpose(-1,-2)@x/len(er)
    full,cov_time=timed(full32,5)
    _,diag_time=timed(lambda:er.square().mean(0),5)
    _,eig_time=timed(lambda:torch.linalg.eigh(full),3)
    eye=torch.eye(192)[None];v=full.diagonal(dim1=-1,dim2=-2).mean(-1)
    stable=full+.01*v[:,None,None]*eye
    _,chol_time=timed(lambda:torch.linalg.cholesky(stable),3)
    # Reuse learned PI input projection only to supply real-valued timing inputs.
    ckpath=ROOT/'artifacts/eda/oracle_v1/transport/pi_seed1/pi_u3000.pt';ck=load(ckpath)['world']
    inputs=F.linear(z[:16,2],ck['embed.weight'],ck['embed.bias']).detach()
    head_times={}
    for name,head in [('linear',torch.nn.Linear(256,192)),('mlp',torch.nn.Sequential(torch.nn.Linear(256,256),torch.nn.GELU(),torch.nn.Linear(256,192)))]:
        def step():
            head.zero_grad(set_to_none=True);value=(head(inputs)-Y[:16]).square().mean();value.backward();return value
        step();_,times=timed(step,20)
        head_times[name]=dict(parameters=sum(p.numel() for p in head.parameters()),**times)
    _,phi_time=timed(lambda:phi(z[:16,3]),20)
    # Select on one set of episodes; transfer unchanged to a disjoint set.
    half_of=torch.empty(len(unique),dtype=torch.long);half_of[order]=torch.arange(len(unique))%2
    left=half_of[index]==0;right=~left
    def risk_parts(mask):
        r0=matrix(e0[mask]);rr=matrix(er[mask]);rc=matrix(ec[mask]);return r0-rr,rc-rr
    Sa,Da=risk_parts(left);Sb,Db=risk_parts(right);transfer=[]
    for floor in (1e-4,.01,.1):
        chosen=metric(Sa,Da,floor)
        if chosen:
            val,q,v=chosen;den=float(v@Sb[q]@v);gap=float(v@Db[q]@v)
            transfer.append(dict(method='full',relative_eigen_floor=floor,q=q,fit_regret=val,
                other_half_skill_denominator=den,other_half_excess_risk=gap,
                other_half_regret=gap/den if den>0 else None))
    diagA=Sa.diagonal(dim1=-1,dim2=-2);dA=Da.diagonal(dim1=-1,dim2=-2)
    valid=diagA>.01*diagA.amax(1,keepdim=True).clamp_min(1e-12)
    ratio=torch.where(valid,dA/diagA.clamp_min(1e-12),-torch.inf)
    flat=int(ratio.argmax());q,j=divmod(flat,192)
    den=float(Sb[q,j,j]);gap=float(Db[q,j,j])
    transfer.append(dict(method='coordinate',relative_diagonal_floor=.01,q=q,j=j,fit_regret=float(ratio[q,j]),
        other_half_skill_denominator=den,other_half_excess_risk=gap,other_half_regret=gap/den if den>0 else None))
    ta=Sa.diagonal(dim1=-1,dim2=-2).sum(-1);da=Da.diagonal(dim1=-1,dim2=-2).sum(-1)
    ratio=torch.where(ta>0,da/ta.clamp_min(1e-12),-torch.inf);q=int(ratio.argmax())
    den=float(Sb[q].trace());gap=float(Db[q].trace())
    transfer.append(dict(method='block_trace',q=q,fit_regret=float(ratio[q]),other_half_skill_denominator=den,
        other_half_excess_risk=gap,other_half_regret=gap/den if den>0 else None))
    # Conditional bootstrap: fixed OOF predictions, resample whole episodes.
    positions=torch.linspace(0,80,8).round().long();r0=e0[:,positions];rr=er[:,positions]
    S8=S[positions];norm=torch.linalg.eigvalsh(S8).abs().amax(-1);noise=[]
    t=time.perf_counter()
    for b in range(32):
        draws=torch.randint(len(unique),(len(unique),),generator=g);counts=torch.bincount(draws,minlength=len(unique))
        weights=counts[index].float();boot=matrix(r0,weights)-matrix(rr,weights)
        err=torch.linalg.eigvalsh(boot-S8).abs().amax(-1);noise.append(err)
    noise=torch.stack(noise);uncertainty=torch.quantile(noise,.95,dim=0)
    ev8=torch.linalg.eigvalsh(S8);retained=(ev8>uncertainty[:,None]).sum(-1)
    boot_time=time.perf_counter()-t
    oldtrain=ROOT/'artifacts/eda/oracle_v1/direct_generator/training/training.json';hist=json.loads(oldtrain.read_text())
    historical={arm:{key:float(value)/hist['totals'][arm]['steps'] for key,value in hist['totals'][arm].items()
                       if key.endswith('_seconds')} for arm in ('point','energy')}
    paths=[Path(__file__),HERE/'PLAN.md',native,idpath,old,ckpath,oldtrain]
    out=dict(scope='TRAIN-only frozen-feature estimator/timing audit; no world training or objective efficacy comparison',
        roots=285,episodes=279,past_frames=3,forecast_horizon=1,queries=81,features_per_query=192,cpu_threads=2,
        target='Frozen prior-audit RFF bank; same seed/weights/scales as real-geometry audit',
        ridge_lambda_per_sample=.01,reference_seconds=ref_time,folds=fold_times,
        oof_mse=dict(history_blind=float(e0.square().mean()),reference=float(er.square().mean()),copy=float(ec.square().mean())),
        reference_beats_history_blind_queries=int((trace>0).sum()),reference_beats_copy_queries=int((D.trace(dim1=-1,dim2=-2)>0).sum()) if False else int((D.diagonal(dim1=-1,dim2=-2).sum(-1)>0).sum()),
        skill_eigenvalues=summary(spectrum),positive_eigen_counts=summary((spectrum>1e-10).sum(-1)),
        negative_eigen_counts=summary((spectrum< -1e-10).sum(-1)),positive_coordinate_skills=int((precision>0).sum()),
        cpu_timings=dict(full_error_matrix=cov_time,diagonal_error=diag_time,full_eigendecomposition=eig_time,
            regularized_cholesky=chol_time,shared_heads_forward_backward=head_times,rff_target_16_roots=phi_time),
        bytes=dict(one_fp32_error_matrix=full.numel()*4,three_fp32_error_matrices=full.numel()*12,
            diagonal_statistics=81*192*4,all_oof_reference_predictions=predref.numel()*4),
        split_episode_transfer=transfer,bootstrap=dict(repeats=32,queries=positions.tolist(),seconds=boot_time,
            spectral_noise95=uncertainty.tolist(),skill_operator_norm=norm.tolist(),qualified_directions=retained.tolist(),
            caveat='Fixed reference fits: omits model-refitting uncertainty. Spectral thresholds are diagnostics, not proof of reference adequacy.'),
        historical_direct_gpu_seconds_per_arm_update=historical,
        historical_direct_scope='Measured past batch16,15targets,35token energy domain; optimizer seconds include backward; not new objective throughput.',
        input_sha256={str(p.relative_to(ROOT)):sha(p) for p in paths},elapsed_seconds=time.perf_counter()-start)
    assert not torch.cuda.is_initialized()
    torch.save(dict(pred0=pred0,predref=predref,target=Y,copy=copy,fold=fold,index=index,S=S,D=D,
        source_sha256=out['input_sha256']),HERE/'reference_statistics.pt')
    (HERE/'results.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print(json.dumps(out,indent=2),flush=True)

if __name__=='__main__':run()
