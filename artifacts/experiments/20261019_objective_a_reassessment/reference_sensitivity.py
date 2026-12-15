"""One prespecified copy-residual reference and scalar/matrix uncertainty audit."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
from measure import *

def run():
    torch.set_num_threads(2);started=time.perf_counter()
    base=load(HERE/'reference_statistics.pt');native=ROOT/'artifacts/eda/mechanistic_spatial_audit_v1/native_features.pt'
    data=load(native)['train'];z=data['raw'].float();actions=data['actions'].long()
    X=z[:,:3].flatten(1);A=F.one_hot(actions[:,2],17).float();P=F.one_hot(actions[:,:2],17).float().flatten(1)/(2**.5)
    Y=base['target'];copy=base['copy'];fold=base['fold'];index=base['index'];epcount=int(index.max())+1
    residual=torch.zeros_like(Y);began=time.perf_counter()
    for f in range(3):
        fit=fold!=f;test=~fit;xm=X[fit].mean(0);xx=X[fit]-xm;xt=X[test]-xm
        scale=xx.square().sum(1).mean();G=xx@xx.T/scale;Gt=xt@xx.T/scale
        H=G+P[fit]@P[fit].T;Ht=Gt+P[test]@P[fit].T;aa=A[fit]@A[fit].T;aat=A[test]@A[fit].T
        K=H*(1+17*aa)+aa+1;Kt=Ht*(1+17*aat)+aat+1
        change=Y[fit]-copy[fit];mean=change.mean(0)
        L=torch.linalg.cholesky(K+.01*int(fit.sum())*torch.eye(int(fit.sum())))
        coef=torch.cholesky_solve((change-mean).flatten(1),L)
        residual[test]=copy[test]+(Kt@coef).reshape(-1,81,192)+mean
    fit_time=time.perf_counter()-began
    g=torch.Generator().manual_seed(2026101910);order=torch.randperm(epcount,generator=g)
    half=torch.empty(epcount,dtype=torch.long);half[order]=torch.arange(epcount)%2
    left=half[index]==0;right=~left;positions=torch.linspace(0,80,8).round().long()
    baseline=base['pred0']-Y;candidate=copy-Y;C0=matrix(baseline);Cc=matrix(candidate);rows={}
    # Identical bootstrap samples across reference candidates.
    gen=torch.Generator().manual_seed(2026101911)
    counts=[torch.bincount(torch.randint(epcount,(epcount,),generator=gen),minlength=epcount)[index].float() for _ in range(32)]
    for name,pred in [('original_ridge',base['predref']),('copy_reference',copy),('copy_residual_ridge',residual)]:
        error=pred-Y;Cr=matrix(error);S=C0-Cr;D=Cc-Cr;spectrum=torch.linalg.eigvalsh(S)
        point=[];diag_noise=[];full_noise=[];S8=S[positions]
        for weights in counts:
            B=matrix(baseline[:,positions],weights)-matrix(error[:,positions],weights)
            delta=B-S8
            point.append(B.diagonal(dim1=-1,dim2=-2))
            diag_noise.append(delta.diagonal(dim1=-1,dim2=-2).abs().amax(-1))
            full_noise.append(torch.linalg.eigvalsh(delta).abs().amax(-1))
        point=torch.stack(point);diag_unc=torch.quantile(torch.stack(diag_noise),.95,dim=0)
        full_unc=torch.quantile(torch.stack(full_noise),.95,dim=0)
        scalar=(S8.diagonal(dim1=-1,dim2=-2)>diag_unc[:,None]).sum(-1)
        vector=(torch.linalg.eigvalsh(S8)>full_unc[:,None]).sum(-1)
        pointwise=(torch.quantile(point,.05,dim=0)>0).sum(-1)
        def parts(mask):return matrix(baseline[mask])-matrix(error[mask]),matrix(candidate[mask])-matrix(error[mask])
        Sa,Da=parts(left);Sb,Db=parts(right);transfer=[]
        for floor in (1e-4,.01,.1):
            x=metric(Sa,Da,floor)
            if x:
                val,q,v=x;den=float(v@Sb[q]@v);gap=float(v@Db[q]@v)
                transfer.append(dict(kind='matrix',floor=floor,q=q,in_half=val,other_half_skill=den,
                    other_half_regret=gap/den if den>0 else None))
        da=Da.diagonal(dim1=-1,dim2=-2);sa=Sa.diagonal(dim1=-1,dim2=-2)
        valid=sa>.01*sa.amax(1,keepdim=True).clamp_min(1e-12)
        ratio=torch.where(valid,da/sa.clamp_min(1e-12),-torch.inf);flat=int(ratio.argmax());q,j=divmod(flat,192)
        den=float(Sb[q,j,j]);gap=float(Db[q,j,j])
        transfer.append(dict(kind='coordinate',q=q,j=j,in_half=float(ratio[q,j]),other_half_skill=den,
            other_half_regret=gap/den if den>0 else None))
        rows[name]=dict(mse=float(error.square().mean()),fractional_gain_over_history_blind=float(1-error.square().mean()/baseline.square().mean()),
            queries_beating_history_blind=int((S.diagonal(dim1=-1,dim2=-2).sum(-1)>0).sum()),
            queries_beating_copy=int((D.diagonal(dim1=-1,dim2=-2).sum(-1)>0).sum()),
            negative_eigenvalues_per_query=summary((spectrum< -1e-10).sum(-1)),
            scalar_pointwise_positive95_counts=pointwise.tolist(),scalar_simultaneous_coordinate_counts=scalar.tolist(),
            matrix_simultaneous_direction_counts=vector.tolist(),diagonal_noise95=diag_unc.tolist(),spectral_noise95=full_unc.tolist(),
            selected_direction_transfer=transfer)
    result=dict(reference_fit_seconds=fit_time,positions=positions.tolist(),bootstrap_repeats=32,
        rows=rows,scope='TRAIN, fixed OOF predictors, three-frame factual histories only; intervals not adjusted over all query groups; no objective training',
        input_sha256={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),HERE/'measure.py',HERE/'AMENDMENT_01.md',HERE/'reference_statistics.pt',native]},
        elapsed_seconds=time.perf_counter()-started)
    assert not torch.cuda.is_initialized()
    torch.save(dict(prediction=residual,source_sha256=result['input_sha256']),HERE/'residual_reference.pt')
    (HERE/'reference_sensitivity.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__':run()
