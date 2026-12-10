"""One fixed, episode-crossfitted reference validation, capped at20 GPU minutes."""
from common import *

def run():
    settings();assert torch.cuda.is_available();beg=time.monotonic()
    def cap():
        if time.monotonic()-beg>1200:raise RuntimeError('Registered1200-second reference cap reached; no automatic extension')
    data=load(OUT/'targets.pt');roots=data['roots'];n=sum(r['pool']=='train' for r in roots);assert n==512
    # Only adaptation TRAIN is read by validation, never DEV targets or outcomes.
    context=data['context'][:n];past=data['past'][:n];tail=data['tail'][:n]
    y=data['y'][:n].float();y2=data['y2'][:n].float();copy=data['copy'][:n].float();V=data['V'].cuda()
    src=pins([HERE/'PROTOCOL.md',HERE/'common.py',Path(__file__),OUT/'targets.pt',*PARENTS.values()])
    fit=torch.tensor([r['split']=='fit' for r in roots[:n]]);cal=torch.tensor([r['split']=='cal' for r in roots[:n]])
    fold=torch.tensor([r['fold'] for r in roots[:n]]);half=torch.tensor([r['half'] for r in roots[:n]])
    ep=[r['episode_id'] for r in roots[:n]]
    indices_fit=torch.where(fit)[0];indices_cal=torch.where(cal)[0]
    cache={}
    for seed in (1,2):
        m=world(seed).cuda().eval()
        for condition in ('full','latest'):
            path=OUT/f'reference/belief_s{seed}_{condition}.pt'
            if path.exists():
                z=load(path);assert z['source_sha256']==src;cache[seed,condition]=(z['b'],z['h']);continue
            bs=[];hs=[];total=n*17
            with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
                for lo in range(0,total,16):
                    cap();ii=torch.arange(lo,min(lo+16,total));rr=ii//17;aa=ii%17
                    b,h=belief(m,context[rr].cuda().float(),past[rr].cuda(),aa.cuda(),repeat=condition=='latest')
                    bs.append(b.half().cpu());hs.append(h.half().cpu())
            z=dict(b=torch.cat(bs).reshape(n,17,81,256),h=torch.cat(hs).reshape(n,17,256),source_sha256=src)
            save(path,z);cache[seed,condition]=(z['b'],z['h']);log(stage='reference_frozen_beliefs',seed=seed,condition=condition,seconds=time.monotonic()-beg)
        del m;torch.cuda.empty_cache()
    def inputs(rr,aa,condition):
        z=context[rr].float()
        pp=past[rr]
        if condition=='latest':z=z[:,-1:].expand(-1,15,-1,-1);pp=torch.zeros_like(pp)
        local=z.transpose(1,2).flatten(2);partner=local[:,PARTNER]
        chunks=[local,partner]
        for seed in (1,2):
            b,h=cache[seed,condition];bb=b[rr,aa].float();hh=h[rr,aa].float()
            chunks.extend([bb,bb[:,PARTNER],hh[:,None].expand(-1,81,-1)])
        act=torch.cat([pp,aa[:,None],tail[rr]],-1)
        chunks.append((17**.5)*F.one_hot(act,17).float().flatten(1)[:,None].expand(-1,81,-1))
        x=torch.cat(chunks,-1).cuda();return F.layer_norm(x,(x.shape[-1],))
    dim=inputs(indices_fit[:2],torch.zeros(2,dtype=torch.long),'full').shape[-1]
    # One fixed linear action-only model, estimated out of episode.
    def tape(rr,aa):
        ac=torch.cat((aa[:,None],tail[rr]),-1)
        return torch.cat((torch.ones(len(rr),1),F.one_hot(ac,17).float().flatten(1)),1).double()
    pred0=torch.empty(n,17,5,81,48,dtype=torch.float16)
    for f in range(4):
        tr=indices_fit[fold[indices_fit]!=f] if f<3 else indices_fit
        te=indices_fit[fold[indices_fit]==f] if f<3 else indices_cal
        ri=tr.repeat_interleave(17);ai=torch.arange(17).repeat(len(tr));X=tape(ri,ai);Y=y[ri,ai].flatten(1).double()
        coef=torch.linalg.solve(X.T@X+.01*len(X)*torch.eye(X.shape[-1],dtype=torch.float64),X.T@Y)
        for rr in te.split(16):
            aa=torch.arange(17).repeat(len(rr));r=rr.repeat_interleave(17)
            pred0[rr]=(tape(r,aa)@coef).float().reshape(len(rr),17,5,81,48).half()
    pred={};histories={}
    for condition in ('full','latest'):
        result=torch.empty(n,17,5,81,48,dtype=torch.float16);history=[]
        for f in range(4):
            cap();torch.manual_seed(SEED+10+f)
            model=FutureHead(dim).cuda()
            # Start exactly at the copy profile; this is a residual reference, not a copied student.
            nn.init.zeros_(model.net[-1].weight);nn.init.zeros_(model.net[-1].bias)
            opt=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=.01)
            tr=indices_fit[fold[indices_fit]!=f] if f<3 else indices_fit
            te=indices_fit[fold[indices_fit]==f] if f<3 else indices_cal
            g=torch.Generator().manual_seed(SEED+100+f)
            for step in range(300):
                cap();rr=tr[torch.randint(len(tr),(32,),generator=g)];aa=torch.randint(17,(32,),generator=g)
                x=inputs(rr,aa,condition);target=y[rr,aa].cuda();cp=copy[rr].cuda()
                opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.bfloat16):out=cp+model(x).float()
                loss=((out-target).square()/V).mean();assert bool(torch.isfinite(loss))
                loss.backward();opt.step()
                if step in (0,99,199,299):history.append(dict(fold=f,step=step+1,loss=float(loss.detach())))
            model.eval()
            with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
                for rr0 in te.split(2):
                    rr=rr0.repeat_interleave(17);aa=torch.arange(17).repeat(len(rr0))
                    out=copy[rr].cuda()+model(inputs(rr,aa,condition)).float()
                    result[rr0]=out.cpu().half().reshape(len(rr0),17,5,81,48)
            save(OUT/f'reference/model_{condition}_fold{f}.pt',dict(model=model.cpu().state_dict(),dim=dim,source_sha256=src))
            log(stage='reference_fit',condition=condition,fold=f,seconds=time.monotonic()-beg)
            del model,opt;torch.cuda.empty_cache()
        pred[condition]=result;histories[condition]=history
    # Risk differences are grouped by independent episode; all first actions share a root.
    def aggregate_episodes(x,rr):
        groups={}
        for i,r in enumerate(rr.tolist()):groups.setdefault(ep[r],[]).append(i)
        return torch.stack([x[ix].mean(0) for ix in groups.values()])
    rr=indices_cal;cy=y[rr];cp=pred['full'][rr].float();p0=pred0[rr].float()
    delta=((p0-cy).square()-(cp-cy).square()).mean(1)
    de=aggregate_episodes(delta,rr);skill=de.mean(0)
    se=de.std(0,unbiased=True)/(len(de)**.5);scale=se.clamp_min(1e-9)
    g=torch.Generator().manual_seed(SEED+5)
    counts=torch.stack([torch.bincount(torch.randint(len(de),(len(de),),generator=g),minlength=len(de)).float()/len(de) for _ in range(500)])
    cap()
    with torch.no_grad():
        db=(counts.cuda()@de.flatten(1).cuda()).reshape(500,5,81,48).cpu()-skill
    # Simultaneous lower guard over all19440 coordinates, not pointwise selected intervals.
    q=float(torch.quantile((db/scale).flatten(1).amax(1),.95));lower=skill-q*scale
    hh=[]
    for h in (0,1):
        idx=torch.where(half[rr]==h)[0];hh.append(delta[idx].mean(0))
    support=(lower>0)&(hh[0]>0)&(hh[1]>0)&(skill>=.05*V.cpu())
    norm=V.cpu()
    def contrasts(p,types):
        pc=p-p.mean(1,keepdim=True);yc=cy-cy.mean(1,keepdim=True)
        return ((pc-yc).square()/norm)[...,types,:,:].mean((1,2,3,4))
    zero=torch.zeros_like(cp);gains={}
    for name,types in [('h1',[0,2]),('h4',[1,3])]:
        diff=contrasts(zero,types)-contrasts(cp,types)
        gains['action_'+name]=bootstrap_mean(aggregate_episodes(diff,rr).numpy())
    fullrisk=((cp-cy).square()/norm)[:,:, [1,3,4]].mean((1,2,3,4))
    laterisk=((pred['latest'][rr].float()-cy).square()/norm)[:,:, [1,3,4]].mean((1,2,3,4))
    gains['history_h4_temporal']=bootstrap_mean(aggregate_episodes(laterisk-fullrisk,rr).numpy())
    qualified=support.flatten(1).sum(-1).tolist()
    passes=all(k>0 for k in qualified) and all(z['low']>0 for z in gains.values())
    result=dict(complete=True,gate_pass=passes,qualified_by_type=qualified,qualified_total=int(support.sum()),
        cal_roots=len(rr),cal_episodes=len(de),fit_roots=len(indices_fit),input_dimension=dim,
        simultaneous_standard_error_multiplier=q,gains=gains,history=histories,
        reference_updates=2400,reference_seconds=time.monotonic()-beg,hard_cap_seconds=1200,
        source_sha256=src,scope='TRAIN-only reference qualification; no retention/world-model success claim')
    cap();save(OUT/'reference/calibration.pt',dict(support=support,skill=skill,skill_lower=lower,V=V.cpu(),
        pred0=pred0,pred_full=pred['full'],pred_latest=pred['latest'],fit=fit,cal=cal,source_sha256=src))
    write(OUT/'reference/result.json',result);log(stage='reference_complete',gate_pass=passes,qualified=qualified,gains=gains,seconds=result['reference_seconds'])
if __name__=='__main__':
    try:run()
    except Exception:
        import traceback
        write(OUT/'reference/error.json',dict(error=traceback.format_exc(),time=time.time()))
        raise
