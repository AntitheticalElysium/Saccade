"""Fixed FIT-only common readers, native labels evaluation-only, no world grads."""
from common import *
BASE=OUT;OUT=BASE/'corrected_followthrough'

def run():
    settings();assert torch.cuda.is_available();start=time.monotonic()
    assert json.loads((OUT/'features/result.json').read_text())['complete']
    d=load(BASE/'targets.pt');calibration=load(OUT/'calibration.pt');labels=load(OUT/'evaluation/native_labels.pt');mom=load(OUT/'evaluation/future_tests_fp32.pt')
    ri=mom['root_indices'];roots=[d['roots'][i] for i in ri.tolist()];split={s:torch.where(torch.tensor([r['split']==s for r in roots]))[0] for s in ('fit','audit','dev')}
    fit=split['fit'];train_idx=(fit[:,None]*17+torch.arange(17)[None]).flatten();V=d['V'];mu=d['y'][ri[fit]].float().mean((0,1))
    sources=pins([Path(__file__),HERE/'common.py',HERE/'CORRECTION_03.md',HERE/'FOLLOWTHROUGH_PROTOCOL.md',HERE/'FOLLOWTHROUGH_EVAL_DETAILS.md',
        BASE/'targets.pt',OUT/'calibration.pt',OUT/'evaluation/native_labels.pt',OUT/'features/result.json',OUT/'evaluation/future_tests_fp32.pt'])
    outputs=OUT/'readers';outputs.mkdir(parents=True,exist_ok=True)
    y=labels['y'][ri];ym=y.mean(2).flatten(0,1)
    def native_readers(name,X,Y=ym,actual=None):
        # X follows the same selected-root/action ordering in all representations.
        assert X.ndim==2 and len(X)==len(ri)*17 and len(Y)==len(X)
        xx=X[train_idx].float();xm=xx.mean(0);xs=xx.std(0,unbiased=False).clamp_min(.1)
        yn=Y[train_idx].float();ym0=yn.mean(0);ys=yn.std(0,unbiased=False).clamp_min(.001)
        x=((xx-xm)/xs).cuda();z=((yn-ym0)/ys).cuda();del xx
        timings={};beg=time.monotonic()
        G=x@x.T;G.diagonal().add_(.01*len(x));L=torch.linalg.cholesky(G)
        alpha=torch.cholesky_solve(z,L);coef=x.T@alpha;del G,L,alpha
        torch.cuda.synchronize();timings['ridge_seconds']=time.monotonic()-beg
        pred={s:{} for s in ('audit','dev')}
        with torch.inference_mode():
            for s in pred:
                idx=(split[s][:,None]*17+torch.arange(17)[None]).flatten();pp=[]
                for chunk in idx.split(256):
                    xe=((X[chunk].float()-xm)/xs).cuda();p=(xe@coef).cpu()*ys+ym0;p[:,2:4].clamp_(0,1);pp.append(p)
                pred[s]['linear']=torch.cat(pp).reshape(len(split[s]),17,-1)
        del coef
        torch.manual_seed(SEED+101);model=nn.Sequential(nn.Linear(X.shape[-1],128),nn.GELU(),nn.Linear(128,4)).cuda()
        opt=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=.01);g=torch.Generator().manual_seed(SEED+102);trace=[];beg=time.monotonic()
        for update in range(300):
            bb=torch.randint(len(x),(128,),generator=g);opt.zero_grad(set_to_none=True)
            p=model(x[bb]);loss=F.mse_loss(p,z[bb,:4]);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step()
            if update in (0,99,199,299):trace.append(dict(update=update+1,loss=float(loss.detach())))
        torch.cuda.synchronize();timings['mlp_seconds']=time.monotonic()-beg;model.eval()
        with torch.inference_mode():
            for s in pred:
                idx=(split[s][:,None]*17+torch.arange(17)[None]).flatten();pp=[]
                for chunk in idx.split(256):
                    xe=((X[chunk].float()-xm)/xs).cuda();p=model(xe).cpu()*ys[:4]+ym0[:4];p[:,2:4].clamp_(0,1);pp.append(p)
                pred[s]['mlp']=torch.cat(pp).reshape(len(split[s]),17,4)
        save(outputs/f'{name}_native.pt',dict(prediction=pred,root_indices={s:ri[split[s]] for s in pred},
            trace=trace,timing=timings,input_dim=X.shape[-1],actual_key0=actual,source_sha256=sources))
        del x,z,model,opt;torch.cuda.empty_cache();return timings
    def body_native_inputs(z):
        b=z['b'].flatten(2);h=z['h'];tail=F.one_hot(d['tail'][ri],17).float().flatten(1)[:,None].expand(-1,17,-1)
        return torch.cat((b,h,tail),-1).flatten(0,1)
    def common_future_reader(name,z,head_path=None):
        # Local shared full-dimensional linear reader; target normalization is fixed across all models.
        matrix=torch.zeros(820,820,device='cuda');rhs=torch.zeros(820,240,device='cuda');count=0
        def X(ii):
            r=ii//17;a=ii%17;b=z['b'][r,a].cuda().float();h=z['h'][r,a].cuda().float()
            return head_inputs(b,h,d['tail'][ri[r]].cuda())
        for ii in train_idx.split(16):
            x=X(ii).flatten(0,1);x=torch.cat((x,torch.ones(len(x),1,device='cuda')),-1)
            target=((d['y'][ri[ii//17],ii%17].float()-mu)/V.sqrt()).permute(0,2,1,3).reshape(-1,240).cuda()
            matrix.add_(x.T@x);rhs.add_(x.T@target);count+=len(x)
        matrix.diagonal().add_(.01*count);coef=torch.linalg.solve(matrix.double(),rhs.double()).float();del matrix,rhs
        learned=None
        if head_path is not None:
            checkpoint=load(head_path);assert checkpoint['head_coordinates']=='FIT_mean_plus_sqrtV_residual'
            learned=FutureHead().cuda().eval();learned.load_state_dict(checkpoint['head'])
        scores={}
        with torch.inference_mode():
            for s in ('audit','dev'):
                ix=(split[s][:,None]*17+torch.arange(17)[None]).flatten();fresh=[];joint=[];copies=[]
                for ii in ix.split(16):
                    x=X(ii);xa=torch.cat((x,torch.ones(*x.shape[:2],1,device='cuda')),-1)
                    pn=(xa@coef).reshape(len(ii),81,5,48).transpose(1,2)
                    p=pn*V.cuda().sqrt()+mu.cuda()
                    target=mom['samples'][ii//17,ii%17].cuda()
                    fresh.append(((p[:,None]-target).square()/V.cuda()).mean((1,2,3,4)).cpu())
                    cp=d['copy'][ri[ii//17]].cuda().float()
                    copies.append(((cp[:,None]-target).square()/V.cuda()).mean((1,2,3,4)).cpu())
                    if learned is not None:
                        with torch.autocast('cuda',dtype=torch.bfloat16):q=calibration['mean'].cuda()+calibration['scale'].cuda()*learned(x).float()
                        joint.append(((q[:,None]-target).square()/V.cuda()).mean((1,2,3,4)).cpu())
                scores[s]=dict(fresh=torch.cat(fresh).reshape(len(split[s]),17),copy=torch.cat(copies).reshape(len(split[s]),17))
                if joint:scores[s]['jointly_trained_head']=torch.cat(joint).reshape(len(split[s]),17)
        save(outputs/f'{name}_future.pt',dict(scores=scores,root_indices={s:ri[split[s]] for s in scores},source_sha256=sources))
        del coef,learned;torch.cuda.empty_cache()
    timing={}
    for seed in (1,2):
        for arm in ('parent','simple','regret'):
            for condition in ('full','latest'):
                name=f's{seed}_{arm}_{condition}';nativepath=outputs/f'{name}_native.pt';futurepath=outputs/f'{name}_future.pt'
                z=load(OUT/f'features/{name}.pt');assert torch.equal(z['root_indices'],ri)
                if nativepath.exists():
                    old=load(nativepath);assert old['source_sha256']==sources;timing[name]=old['timing']
                else:timing[name]=native_readers(name,body_native_inputs(z))
                if futurepath.exists():assert load(futurepath)['source_sha256']==sources
                else:common_future_reader(name,z,None if arm=='parent' else OUT/f'training/s{seed}_{arm}_u1000.pt')
                log(stage='common_readers',model=name,seconds=time.monotonic()-start)
                del z;torch.cuda.empty_cache()
    pcname='true_future_raw_key0';pcpath=outputs/f'{pcname}_native.pt'
    if pcpath.exists():assert load(pcpath)['source_sha256']==sources
    else:
        rows=[]
        for i in ri.tolist():
            r=d['roots'][i];q=load(BASE/f"encoded/{r['id']}.pt")
            current=q['context'][-1].flatten()[None].expand(17,-1)
            future=q['future'][:,0].flatten(1)
            ac=torch.cat((torch.arange(17)[:,None],d['tail'][i,None].expand(17,-1)),-1)
            rows.append(torch.cat((current,future,F.one_hot(ac,17).half().flatten(1)),-1))
        X=torch.cat(rows);del rows
        key0=labels['y'][ri,:,0].flatten(0,1)
        timing[pcname]=native_readers(pcname,X,key0,actual=True);del X
    # Generic constant and action-tape-only evaluation baselines, never world inputs.
    tape=torch.cat((torch.arange(17)[None,:,None].expand(len(ri),-1,-1),d['tail'][ri,None].expand(-1,17,-1)),-1)
    X=F.one_hot(tape,17).float().flatten(2).flatten(0,1);X=torch.cat((X,torch.ones(len(X),1)),-1)
    xf=X[train_idx].double();coef=torch.linalg.solve(xf.T@xf+.01*len(xf)*torch.eye(xf.shape[1],dtype=torch.float64),xf.T@ym[train_idx].double())
    baseline={}
    for s in ('audit','dev'):
        idx=(split[s][:,None]*17+torch.arange(17)[None]).flatten();p=(X[idx].double()@coef).float().reshape(len(split[s]),17,12);p[:,:,2:4].clamp_(0,1)
        constant=torch.zeros_like(p);constant[:,:,2:4]=1
        baseline[s]=dict(action_only=p,constant=constant,root_indices=ri[split[s]])
    save(outputs/'baselines.pt',dict(scores=baseline,source_sha256=sources))
    write(outputs/'result.json',dict(complete=True,seconds=time.monotonic()-start,timing=timing,source_sha256=sources))
    log(stage='readers_complete',seconds=time.monotonic()-start)
if __name__=='__main__':run()
