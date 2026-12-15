"""Corrected, bounded Part-B diagnostic; CPU FP32, never an optimizer step.

Cut the exact chain rule at native ViT outputs and projected patches. Every
normalization cohort is whole; only stateless ViT/PatchPredictor are streamed.
Six weighted loss-path gradients reach ONLY encoder.backbone parameters.
"""
from __future__ import annotations
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ.setdefault('OMP_NUM_THREADS','4')
os.environ.setdefault('MKL_NUM_THREADS','4')
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
import argparse, dataclasses, gc, hashlib, json, math, re, sys, time
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[3]
HERE=Path(__file__).resolve().parent
OUT=ROOT/'artifacts/eda/backbone_mechanism_v2'
S2=ROOT/'artifacts/eda/spatial_encoder_v1'
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'artifacts/experiments/20261016_spatial_encoder'))
from d4mj.config import load_recipe
from d4mj.lewm import LeWMEncoder,LeWMWorld,LeWMProjector,SIGReg
from d4mj.data import load_joint_corpus,JointSampler
from d4mj.train import optimizer
from spatial_encoder import PatchPredictor,IDMHead
import metric_cpu as MET

TERMS=('cls_pred','cls_sigreg','patch_mse_input','patch_mse_target','router_ce','patch_sigreg')
PROTOCOL=HERE/'CORRECTED_PART_B_PROTOCOL.md'

def load(p):return torch.load(p,map_location='cpu',weights_only=False,mmap=True)
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()
def thash(x):return hashlib.sha256(x.detach().contiguous().numpy().tobytes()).hexdigest()
def write(p,z):
    tmp=Path(str(p)+'.tmp');tmp.write_text(json.dumps(z,indent=2,allow_nan=False)+'\n');tmp.replace(p)
def flat(gs,ps):return torch.cat([(torch.zeros_like(p) if g is None else g).detach().reshape(-1) for g,p in zip(gs,ps)])
def rel(a,b):return float((a.double()-b.double()).norm()/a.double().norm().clamp_min(1e-20))
def group(name):
    m=re.search(r'(?:encoder\.layer|layers|layer)\.(\d+)\.',name)
    if m:
        i=int(m[1]);return 'blocks_1-4' if i<4 else ('blocks_5-8' if i<8 else 'blocks_9-12')
    if name.startswith('embeddings.'):return 'patch_pos_cls_embeddings'
    if name.startswith('layernorm.'):return 'final_norm'
    raise ValueError('unclassified true-ViT parameter '+name)

def hidden(enc,frames):
    """Native backbone path; deliberately bypass CLS projector and its BN."""
    x=frames.permute(0,3,1,2).contiguous().float()/255.
    x=(x-enc.pixel_mean)/enc.pixel_std
    return enc.backbone(x,interpolate_pos_encoding=True).last_hidden_state

@torch.no_grad()
def cache_hidden(enc,frames,micro):
    return torch.cat([hidden(enc,frames[i:i+micro]).detach() for i in range(0,len(frames),micro)])

def chunk_sig(values,generator,chunk=64):
    """Source SIGReg, exactly averaged over all1024 directions; small graphs."""
    dr=torch.randn(values.shape[-1],1024,generator=generator)
    dr=dr/dr.norm(dim=0,keepdim=True)
    leaf=values.detach().requires_grad_(True);grad=torch.zeros_like(leaf);value=0.
    for i in range(0,1024,chunk):
        d=dr[:,i:i+chunk];loss=SIGReg(17,len(d.T))(leaf,directions=d)*(len(d.T)/1024)
        grad+=torch.autograd.grad(loss,leaf)[0].detach();value+=float(loss.detach())
    return value,grad,thash(dr)

def head_cotangents(enc,world,proj,pred,h,actions,bi,predictor_micro):
    B,T=actions.shape[0],4;assert h.shape==(B*T,82,192)
    cls=h[:,0].detach().requires_grad_(True)
    patch=h[:,1:].detach().requires_grad_(True)
    before=[int(x.num_batches_tracked) for x in (enc.projector[1],proj[1],world.predictor_projector[1])]
    z=enc.projector(cls).view(B,T,1,192)
    zp=proj(patch.reshape(-1,192)).view(B,T,81,192)
    # The Mamba predictor's train BN also consumes its entireB*(T-1) cohort.
    pc=world.teacher(z,actions,backend='reference').predicted
    lp=(pc-z[:,1:]).square().mean()
    lp_value=float(lp.detach())
    gc=torch.autograd.grad(lp,cls,retain_graph=True)[0].detach()
    crng=torch.Generator().manual_seed(77+bi)
    sv,sg,cs_sha=chunk_sig(z.detach()[:,:,0].transpose(0,1),crng)
    gsl=torch.autograd.grad(z,cls,grad_outputs=.09*sg.transpose(0,1)[:,:,None],retain_graph=False)[0].detach()
    del z,pc,lp
    gz={t:torch.zeros_like(zp) for t in TERMS[2:]}
    mse,ce=0.,0.;check=None
    den=B*2*81
    for start in range(0,B,predictor_micro):
        stop=min(B,start+predictor_micro)
        zz=zp[start:stop].detach().requires_grad_(True)
        prev=zz[:,0:2].flatten(0,1);cur=zz[:,1:3].flatten(0,1);tgt=zz[:,2:4].flatten(0,1)
        cand,router=pred(prev,cur,actions[start:stop,1:3].flatten())
        err=(cand-tgt[:,:,None]).square().mean(-1);best=err.argmin(-1)
        choose=lambda e:e.gather(-1,best[...,None]).sum()/den
        li=choose((cand-tgt.detach()[:,:,None]).square().mean(-1))
        lt=choose((cand.detach()-tgt[:,:,None]).square().mean(-1))
        lr=.1*F.cross_entropy(router.flatten(0,1),best.flatten(),reduction='sum')/den
        gi=torch.autograd.grad(li,zz,retain_graph=True)[0].detach()
        gt=torch.autograd.grad(lt,zz,retain_graph=True)[0].detach()
        gr=torch.autograd.grad(lr,zz,retain_graph=True)[0].detach()
        if start==0:
            direct=torch.autograd.grad(choose(err),zz,retain_graph=False)[0].detach()
            check=rel(direct,gi+gt);assert check<2e-5,check
        gz['patch_mse_input'][start:stop]=gi;gz['patch_mse_target'][start:stop]=gt;gz['router_ce'][start:stop]=gr
        mse+=float(li.detach());ce+=float(lr.detach())
        del zz,prev,cur,tgt,cand,router,err,li,lt,lr,gi,gt,gr
    prng=torch.Generator().manual_seed(88+bi)
    pick=torch.randperm(B*81,generator=prng)[:512]
    values=zp.detach().permute(1,0,2,3).reshape(T,B*81,192)[:,pick]
    ps,pg,ps_sha=chunk_sig(values,prng)
    pp=torch.zeros(T,B*81,192);pp[:,pick]=pg*(.09*128/512)
    gz['patch_sigreg']=pp.reshape(T,B,81,192).permute(1,0,2,3).contiguous()
    out={t:torch.zeros_like(h) for t in TERMS}
    out['cls_pred'][:,0]=gc;out['cls_sigreg'][:,0]=gsl
    for j,t in enumerate(TERMS[2:]):
        out[t][:,1:]=torch.autograd.grad(zp,patch,grad_outputs=gz[t],retain_graph=j<3)[0].detach()
    after=[int(x.num_batches_tracked) for x in (enc.projector[1],proj[1],world.predictor_projector[1])]
    assert all(a-b==1 for a,b in zip(after,before)),(before,after)
    # Target-path scalar is deliberately NOT added a second time.
    losses={'cls_pred':lp_value,'cls_sigreg':.09*sv,
            'patch_mse':mse,'router_ce_weighted':ce,'patch_sigreg_weighted':ps*(.09*128/512)}
    losses['total_functional_loss']=sum(losses.values())
    return out,losses,dict(mse_path_gradient_sum_relative_error=check,BN_num_batches_delta=[a-b for a,b in zip(after,before)],
        cls_directions_sha256=cs_sha,patch_pick_sha256=thash(pick),patch_directions_sha256=ps_sha,
        cotangent_norms={t:float(v.double().norm()) for t,v in out.items()})

def backbone_vjp(enc,frames,cots,micro,tag='',check_out=None):
    named=list(enc.backbone.named_parameters());ps=[p for _,p in named]
    assert all('projector' not in n for n,_ in named)
    result={t:torch.zeros(sum(p.numel() for p in ps)) for t in cots}
    start_time=time.time()
    for i in range(0,len(frames),micro):
        hh=hidden(enc,frames[i:i+micro])
        summed_chunk=torch.zeros_like(next(iter(result.values()))) if i==0 else None
        for j,(t,c) in enumerate(cots.items()):
            gs=torch.autograd.grad(hh,ps,grad_outputs=c[i:i+micro],retain_graph=i==0 or j<len(cots)-1,allow_unused=True)
            vv=flat(gs,ps);result[t]+=vv
            if i==0:summed_chunk+=vv
        if i==0:
            direct=flat(torch.autograd.grad(hh,ps,grad_outputs=sum(c[i:i+micro] for c in cots.values()),allow_unused=True),ps)
            err=rel(direct,summed_chunk);assert err<2e-5,err
            if check_out is not None:check_out['ViT_first_micro_gradient_sum_relative_error']=err
            del direct,summed_chunk
        del hh,gs
        if i==0 or (i+micro)%(micro*8)==0 or i+micro>=len(frames):
            print(json.dumps({'stage':'backbone_vjp','tag':tag,'frames':min(i+micro,len(frames)),'total':len(frames),'seconds':round(time.time()-start_time,1)}),flush=True)
    return result

def vector_report(g,named):
    names=list(g);a=torch.stack([g[n].double() for n in names]);gram=a@a.T
    total=gram.sum();norms=gram.diag().clamp_min(0).sqrt();tn=total.clamp_min(0).sqrt()
    if not bool(total>1e-24):
        raise RuntimeError('Near-zero total gradient: allocation unavailable, do not interpret percentages')
    terms={n:dict(additive_projection=float(gram[i].sum()/total),norm_ratio_not_share=float(norms[i]/tn),
                  cosine_with_total=float(gram[i].sum()/(norms[i]*tn).clamp_min(1e-30))) for i,n in enumerate(names)}
    groups={};offset=0
    for n,p in named:
        groups.setdefault(group(n),[]).append((offset,offset+p.numel()));offset+=p.numel()
    report=dict(total_norm=float(tn),terms=terms,cosines={n:{m:float(gram[i,j]/(norms[i]*norms[j]).clamp_min(1e-30)) for j,m in enumerate(names)} for i,n in enumerate(names)},groups={})
    for gr,slices in groups.items():
        gg={n:torch.cat([g[n][lo:hi] for lo,hi in slices]) for n in names}
        mat=torch.stack([gg[n].double() for n in names]);grm=mat@mat.T;den=grm.sum()
        report['groups'][gr]=dict(total_norm=float(den.clamp_min(0).sqrt()),additive_projection={n:float(grm[i].sum()/den) if den>1e-30 else None for i,n in enumerate(names)})
    report['projection_sum']=sum(t['additive_projection'] for t in terms.values())
    report['total_cancellation_ratio']=float(tn/norms.sum().clamp_min(1e-30))
    assert abs(report['projection_sum']-1)<1e-6 and math.isfinite(float(tn))
    return report

def build_models(ck):
    cfg=load_recipe(ROOT/'d4mj/recipes/lewm_mamba_raw.json')
    enc=LeWMEncoder(cfg).train();world=LeWMWorld(cfg).train()
    proj=LeWMProjector(192,cfg.encoder).train();pred=PatchPredictor(4).train();idm=IDMHead().train()
    for m,key in [(enc,'encoder'),(world,'world'),(proj,'patch_proj'),(pred,'predictor'),(idm,'idm')]:m.load_state_dict(ck[key])
    # Bind checkpoint state by the ORIGINAL optimizer's module/group ORDER.
    opt=optimizer([enc,world,proj,pred,idm],cfg.joint,exclude_vectors=True)
    assert [len(g['params']) for g in opt.param_groups]==[len(g['params']) for g in ck['optimizer']['param_groups']]
    opt.load_state_dict(ck['optimizer'])
    named=list(enc.backbone.named_parameters());ps=[p for _,p in named];pre=[];mapping=[]
    assert set(group(n) for n,_ in named)=={'patch_pos_cls_embeddings','blocks_1-4','blocks_5-8','blocks_9-12','final_norm'}
    for n,p in named:
        matches=[(gi,pi,g) for gi,g in enumerate(opt.param_groups) for pi,pp in enumerate(g['params']) if pp is p]
        assert len(matches)==1
        gi,pi,grp=matches[0];sid=ck['optimizer']['param_groups'][gi]['params'][pi];st=opt.state[p]
        assert st['exp_avg_sq'].shape==p.shape and st['exp_avg'].shape==p.shape
        assert torch.equal(st['exp_avg_sq'],ck['optimizer']['state'][sid]['exp_avg_sq'])
        b2=grp['betas'][1];step=float(st['step']);eps=grp['eps']
        pre.append((1/((st['exp_avg_sq'].float()/(1-b2**step)).sqrt()+eps)).flatten())
        mapping.append(dict(name='backbone.'+n,shape=list(p.shape),optimizer_group=gi,group_position=pi,saved_state_id=sid,step=step))
    for m in (world,proj,pred,idm,enc.projector):m.requires_grad_(False)
    # ViT has no dropout or batch statistics. Disabling activation checkpointing
    # only on this private clone avoids needless repeated forwards in tiny VJPs.
    enc.backbone.gradient_checkpointing_disable()
    assert all(not isinstance(m,nn.Dropout) or m.p==0 for m in enc.backbone.modules())
    del opt,idm
    return enc,world,proj,pred,torch.cat(pre),mapping

def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    p=OUT/'train_batches.pt'
    if p.exists():return load(p)['batches']
    cfg=load_recipe(ROOT/'d4mj/recipes/lewm_mamba_raw.json')
    eps,contract=load_joint_corpus([ROOT/'artifacts/craftax_expert_store_v1',ROOT/'artifacts/craftax_support_v2'],cfg)
    sampler=JointSampler(eps,cfg,torch.Generator().manual_seed(20261110));batches=[sampler.sample() for _ in range(4)]
    torch.save({'batches':batches,'dataset_contract':contract,'seed':20261110},p)
    write(OUT/'train_ids.json',dict(seed=20261110,batches=[{'episode_ids':b.episode_ids,'starts':b.starts.tolist(),'frames_sha256':thash(b.frames),'actions_sha256':thash(b.actions)} for b in batches]))
    return batches

def prepare_draws():
    path=OUT/'regularizer_draws.pt'
    if path.exists():return load(path)
    draws=[]
    for bi in range(4):
        c=torch.Generator().manual_seed(77+bi);p=torch.Generator().manual_seed(88+bi)
        cd=torch.randn(192,1024,generator=c);cd/=cd.norm(dim=0,keepdim=True)
        pick=torch.randperm(128*81,generator=p)[:512]
        pd=torch.randn(192,1024,generator=p);pd/=pd.norm(dim=0,keepdim=True)
        draws.append(dict(cls_directions=cd,patch_pick=pick,patch_directions=pd))
    torch.save(draws,path);return draws

def reset_BN(enc,world,proj,ck):
    for bn,state,prefix in [(enc.projector[1],ck['encoder'],'projector.1.'),(proj[1],ck['patch_proj'],'1.'),
                            (world.predictor_projector[1],ck['world'],'predictor_projector.1.')]:
        for field in ('running_mean','running_var','num_batches_tracked'):
            getattr(bn,field).copy_(state[prefix+field])

def checkpoint_run(seed,step,batches,panel,args):
    begin=time.time();path=S2/f'stage2_mop_sig_s{seed}/step-{step:06d}.pt';ck=load(path)
    assert ck['arm']=='mop_sig' and ck['update']==step and ck['seed']==20260730+seed
    enc,world,proj,pred,pre,mapping=build_models(ck)
    names=list(enc.backbone.named_parameters());allg=[];losses=[];checks=[];draws=prepare_draws()
    for bi,b in enumerate(batches):
        reset_BN(enc,world,proj,ck)
        frames=b.frames.flatten(0,1);h=cache_hidden(enc,frames,args.vit_micro)
        cs,ls,ch=head_cotangents(enc,world,proj,pred,h,b.actions.long(),bi,args.predictor_micro)
        assert ch['cls_directions_sha256']==thash(draws[bi]['cls_directions'])
        assert ch['patch_pick_sha256']==thash(draws[bi]['patch_pick'])
        assert ch['patch_directions_sha256']==thash(draws[bi]['patch_directions'])
        ch['BN_reset_to_checkpoint_before_cohort']=True
        g=backbone_vjp(enc,frames,cs,args.vit_micro,tag=f's{seed}_{step}_b{bi}',check_out=ch)
        allg.append(g);losses.append(ls);checks.append(ch)
        del h,cs;gc.collect()
        print(json.dumps({'stage':'TRAIN_batch_complete','seed':seed,'step':step,'batch':bi,'elapsed_s':round(time.time()-begin,1)}),flush=True)
    # Metric cotangents are evaluated on real saved FIT frames, never training labels.
    enc.eval();mf=panel['frames'];hm=cache_hidden(enc,mf,args.vit_micro)
    mr=MET.token_metric_gradients(hm[:,1:],panel,device='cpu',metric_dtype=torch.float32)
    mc={k:torch.cat([torch.zeros(len(v),1,192),v],1) for k,v in mr['gradients'].items()}
    metric_check={}
    mg=backbone_vjp(enc,mf,mc,args.vit_micro,tag=f's{seed}_{step}_METRICS',check_out=metric_check)
    avg={t:sum(g[t] for g in allg)/len(allg) for t in TERMS};u={t:avg[t]*pre for t in TERMS}
    raw=vector_report(avg,names);adam=vector_report(u,names)
    effects={}
    for mn,gm in mg.items():
        pb={t:[-float(torch.dot(gm.double(),(gb[t]*pre).double())) for gb in allg] for t in TERMS}
        ee={t:sum(vals)/len(vals) for t,vals in pb.items()};den=sum(abs(v) for v in ee.values())
        normM=float(gm.double().norm())
        thresholds={t:1e-5*normM*float(u[t].double().norm()) for t in TERMS}
        batch_thresholds={t:[1e-5*normM*float((gb[t]*pre).double().norm()) for gb in allg] for t in TERMS}
        effects[mn]=dict(value=mr['values'][mn],effect_per_term=ee,total=sum(ee.values()),share_of_absolute_effect={t:v/den if den else None for t,v in ee.items()},
                         cancellation_ratio=abs(sum(ee.values()))/den if den else None,
                         numerical_sign_tolerance=thresholds,
                         resolved_harmful={t:ee[t]>thresholds[t] for t in TERMS},
                         resolved_helpful={t:ee[t]<-thresholds[t] for t in TERMS},
                         normalized_directional_effect={t:ee[t]/max(normM*float(u[t].double().norm()),1e-30) for t in TERMS},
                         per_TRAIN_batch_effects=pb,positive_batch_counts={t:sum(v>0 for v in vals) for t,vals in pb.items()},
                         per_batch_resolved_harmful_counts={t:sum(v>tol for v,tol in zip(pb[t],batch_thresholds[t])) for t in TERMS},
                         label='Local minus-gradient directional derivative under saved second-moment preconditioning; not an AdamW update or historical causal attribution')
    coherence={t:float((avg[t]*len(allg)).double().norm()/sum(g[t].double().norm() for g in allg).clamp_min(1e-30)) for t in TERMS}
    pcoherence={t:float((u[t]*len(allg)).double().norm()/sum((g[t]*pre).double().norm() for g in allg).clamp_min(1e-30)) for t in TERMS}
    result=dict(seed=seed,step=step,CPU_FP32=True,Mamba_backend='reference',training_precision='historicalGPU_bf16; numericaldiagnosticadaptation',
                train_batches=len(batches),raw=raw,saved_second_moment_preconditioned=adam,first_order_effects=effects,
                raw_gradient_cross_batch_coherence=coherence,preconditioned_gradient_cross_batch_coherence=pcoherence,
                per_cohort_raw=[vector_report(g,names) for g in allg],
                per_cohort_preconditioned=[vector_report({t:g[t]*pre for t in TERMS},names) for g in allg],
                loss_scalars=losses,checks=checks,metric_VJP_check=metric_check,metric_parts=mr.get('parts',{}),
                parameter_selection='encoder.backbone ONLY; CLS projector excluded',parameter_count=sum(p.numel() for _,p in names),parameter_names=[n for n,_ in names],
                optimizer_binding=mapping,checkpoint=str(path),checkpoint_sha256=sha(path),elapsed_s=time.time()-begin,
                sources_sha256={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),HERE/'metric_cpu.py',PROTOCOL,OUT/'train_batches.pt',OUT/'panel.pt',OUT/'regularizer_draws.pt']})
    tag=f's{seed}_{step}';dest=OUT/('smoke_'+tag+'.json' if args.smoke else tag+'.json');write(dest,result)
    if not args.smoke:
        torch.save(dict(raw=avg,metric_gradients=mg,preconditioner=pre,parameter_names_shapes=[(n,list(p.shape)) for n,p in names],checkpoint_sha256=result['checkpoint_sha256']),OUT/(tag+'_vectors.pt'))
    del enc,world,proj,pred,ck,allg,hm,mc,mg,avg,u,pre;gc.collect()
    print(json.dumps({'stage':'checkpoint_complete','seed':seed,'step':step,'elapsed_s':round(time.time()-begin,1),'path':str(dest)}),flush=True)
    return result

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--threads',type=int,default=4);ap.add_argument('--vit-micro',type=int,default=32)
    ap.add_argument('--out',type=Path,default=OUT)
    ap.add_argument('--predictor-micro',type=int,default=8);ap.add_argument('--seeds',default='1,2');ap.add_argument('--steps',default='1000,2000,4000,10000')
    ap.add_argument('--smoke',action='store_true');args=ap.parse_args();torch.set_num_threads(args.threads)
    assert args.out.resolve()==OUT,'registered output directory is fixed; preserve old artifacts'
    assert PROTOCOL.exists(),'amendment must exist before execution';batches=prepare()
    panel=load(OUT/'panel.pt') if (OUT/'panel.pt').exists() else MET.save_legacy_panel(OUT/'panel.pt')
    if args.smoke:batches=batches[:1]
    results={}
    for s in map(int,args.seeds.split(',')):
        for k in map(int,args.steps.split(',')):
            dest=OUT/f's{s}_{k}.json'
            if dest.exists() and not args.smoke:
                rr=json.loads(dest.read_text());assert rr['sources_sha256'][str(Path(__file__).relative_to(ROOT))]==sha(__file__),'code changed; do not silently resume'
            else:rr=checkpoint_run(s,k,batches,panel,args)
            results[f'mop_s{s}@{k}']=rr
            if not args.smoke:write(OUT/'grad.json',dict(complete=len(results)==8,numerics='CPU_FP32_reference',checkpoints=results))
    print(json.dumps({'stage':'all_requested_checkpoints_complete','smoke':args.smoke,'count':len(results)}),flush=True)

if __name__=='__main__':main()
