"""Pre-training falsification of the history wrapper, loss and exact-resume contract."""
from context_world import *
import copy,gc,time
import train_gpu as T
import audit_s5_direct as A5
import direct_model as DM
from d4mj.train import phase_optimizer

def run():
    c=settings();torch.manual_seed(20261019);assert torch.cuda.is_available();scroll=A5.load_scroll()
    data=load(OUT/'data.pt');tokens=np.memmap(POOL/'tokens.f16',dtype=np.float16,mode='r',shape=tuple(data['shape']));labels=load(POOL/'labels.pt');tape=load(OUT/'tape_s1.pt')
    w=world(1).train();native=PI.PIWorld(init_seed=7).cuda().train();native.load_state_dict(load(PARENTS[1])['world'])
    assert digest(w)==digest(native) and groups(w)==groups(native)
    bn=sum(isinstance(x,torch.nn.modules.batchnorm._BatchNorm) for x in w.modules());assert bn==0
    fr,ac=batch(tokens,labels,tape,0,0,'short15');noise=DM.draw_noise((4,16),torch.Generator().manual_seed(2026101940))[0].cuda()
    assert torch.equal(native.inputs(fr,ac),w.inputs(fr,ac))
    l1,s1=PT.losses(native,fr,ac,noise,c,scroll);l1.backward()
    l2,s2=losses(w,fr,ac,noise,c,scroll);l2.backward();assert s1==s2 and float(l1)==float(l2)
    gd=0.;unused=[]
    for (n,p),(nn,q) in zip(native.named_parameters(),w.named_parameters()):
        assert n==nn and (p.grad is None)==(q.grad is None)
        if p.grad is None:unused.append(n);continue
        gd=max(gd,float((p.grad-q.grad).abs().max()))
    assert gd<=1e-6,gd
    param_count=sum(p.numel() for p in w.parameters());del native,l1,l2;w.zero_grad(set_to_none=True);gc.collect();torch.cuda.empty_cache()
    # Longest registered input, explicit gradient from the scored suffix to its old prefix.
    smoke=copy.deepcopy(tape);smoke['starts'][:2]=48
    fr,ac=batch(tokens,labels,smoke,0,0,'long63');fr.requires_grad_(True)
    loss,_=losses(w,fr,ac,noise,c,scroll);loss.backward();oldnorm=float(fr.grad[:,:48].norm());assert oldnorm>0 and torch.isfinite(fr.grad).all()
    del loss,fr,ac;w.zero_grad(set_to_none=True);gc.collect();torch.cuda.empty_cache()
    with torch.no_grad():
        x,a=batch(tokens,labels,smoke,0,0,'long63');x=x[:1];a=a[:1]
        b,_=w.backbone_full(x,a);y=x.clone();y[:,-1]=torch.randn_like(y[:,-1]);bb,_=w.backbone_full(y,a)
        causal=float((b[:,:-1]-bb[:,:-1]).abs().max());assert causal==0
    del b,bb,x,y,a,w;gc.collect();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
    # Longest inputs at every microbatch. Compare two uninterrupted updates to reload after update one.
    def start():
        ww=world(1).train();oo=phase_optimizer([ww],c);gg=torch.Generator().manual_seed(2026101941)
        torch.manual_seed(2026101942);torch.cuda.manual_seed_all(2026101942);return ww,oo,gg
    w,opt,g=start();began=time.time();z1=T.update(w,opt,c,scroll,tokens,labels,smoke,0,'long63',g)
    resume=dict(world={k:v.detach().cpu().clone() for k,v in w.state_dict().items()},optimizer=copy.deepcopy(opt.state_dict()),
        noise_rng=g.get_state(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all())
    save(OUT/'smoke/resume.pt',resume)
    z2=T.update(w,opt,c,scroll,tokens,labels,smoke,1,'long63',g);expected={k:v.detach().cpu().clone() for k,v in w.state_dict().items()}
    erng=(g.get_state(),torch.get_rng_state(),torch.cuda.get_rng_state_all());del w,opt,resume;gc.collect();torch.cuda.empty_cache()
    w,opt,g=start();zz=load(OUT/'smoke/resume.pt');w.load_state_dict(zz['world']);opt.load_state_dict(zz['optimizer']);g.set_state(zz['noise_rng'])
    torch.set_rng_state(zz['torch_rng']);torch.cuda.set_rng_state_all(zz['cuda_rng']);z3=T.update(w,opt,c,scroll,tokens,labels,smoke,1,'long63',g)
    diff=max(float((v.detach().cpu()-expected[k]).abs().max()) for k,v in w.state_dict().items());assert diff<=1e-6,diff
    assert torch.equal(erng[0],g.get_state()) and torch.equal(erng[1],torch.get_rng_state()) and all(torch.equal(x,y) for x,y in zip(erng[2],torch.cuda.get_rng_state_all()))
    src=pins([*sources(),HERE/'GRADIENT_ROUNDING_AMENDMENT.md',Path(T.__file__),Path(__file__),PARENTS[1],OUT/'data.pt',OUT/'tape_s1.pt'])
    result=dict(complete=True,parameters=param_count,BN_modules=bn,initial_state_and_groups_exact=True,native_inputs_exact=True,
        original_short_loss_and_statistics_exact=True,short_gradient_maxdiff=gd,unused_parameter_names=unused,
        longest_input_shape=[4,64,81,192],old_prefix_gradient_norm=oldnorm,causal_future_effect=causal,resume_parameter_maxdiff=diff,
        resume_rng_exact=True,peak_GiB=torch.cuda.max_memory_allocated()/2**30,seconds=time.time()-began,
        update1=z1,uninterrupted_update2=z2,resumed_update2=z3,source_sha256=src)
    write(HERE/'mechanics.json',result);print(json.dumps(result),flush=True)

if __name__=='__main__':run()
