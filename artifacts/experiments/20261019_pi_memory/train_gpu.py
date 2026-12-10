"""Paired continuation; no semantic labels/evaluation frames enter optimization."""
from context_world import *
import argparse,copy,time
import direct_model as DM
import transport_model as TM
import audit_s5_direct as A5
from d4mj.train import phase_optimizer,_phase_lr

def update(w,opt,config,scroll,tokens,labels,tape,u,arm,noise_rng):
    opt.zero_grad();stats=[]
    for m in range(4):
        fr,ac=batch(tokens,labels,tape,u,m,arm)
        noise=DM.draw_noise((4,16),noise_rng)[0].cuda()
        TM.draw_gumbel((4,16),noise_rng) # Preserve and pair original Gaussian/Gumbel stream consumption.
        loss,z=losses(w,fr,ac,noise,config,scroll);assert torch.isfinite(loss)
        (loss/4).backward();stats.append(z)
    for g in opt.param_groups:g['lr']=_phase_lr(config,u)
    norm=torch.nn.utils.clip_grad_norm_(list(w.parameters()),1,error_if_nonfinite=True);opt.step()
    return dict(**{k:sum(z[k] for z in stats)/4 for k in stats[0]},gradient_norm=float(norm))

def run():
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True,choices=(1,2));p.add_argument('--arm',required=True,choices=('short15','long63'))
    p.add_argument('--stop-after',type=int,default=3000);a=p.parse_args();assert 1<=a.stop_after<=3000
    c=settings();assert torch.cuda.is_available();data=load(OUT/'data.pt');tape=load(OUT/f'tape_s{a.seed}.pt');assert data['complete']
    f=POOL/'tokens.f16';assert f.stat().st_size==data['token_fingerprint']['size'] and f.stat().st_mtime_ns==data['token_fingerprint']['mtime_ns']
    labels=load(POOL/'labels.pt');tokens=np.memmap(f,mode='r',dtype=np.float16,shape=tuple(data['shape']))
    w=world(a.seed).train();assert not any(isinstance(x,torch.nn.modules.batchnorm._BatchNorm) for x in w.modules())
    opt=phase_optimizer([w],c);noise_rng=torch.Generator().manual_seed(2026101910+a.seed);torch.manual_seed(2026101920+a.seed);torch.cuda.manual_seed_all(2026101920+a.seed)
    d=OUT/f'training/s{a.seed}_{a.arm}';d.mkdir(parents=True,exist_ok=True)
    src=pins([*sources(),Path(__file__),PARENTS[a.seed],OUT/'data.pt',OUT/f'tape_s{a.seed}.pt',HERE/'mechanics.json'])
    contract=dict(format='pi_memory_v1',seed=a.seed,arm=a.arm,updates=3000,noise_seed=2026101910+a.seed,
        initialization_digest=digest(w),parameter_no_decay=groups(w),source_sha256=src,extra_history_loss_targets=False,semantic_labels=False)
    cid=hashlib.sha256(json.dumps(contract,sort_keys=True).encode()).hexdigest()
    if (d/'contract.json').exists():assert json.loads((d/'contract.json').read_text())==contract
    else:write(d/'contract.json',contract)
    start=0;history=[];elapsed=0
    if (d/'state.pt').exists():
        z=load(d/'state.pt');assert z['contract_id']==cid;w.load_state_dict(z['world']);opt.load_state_dict(z['optimizer']);noise_rng.set_state(z['noise_rng'])
        torch.set_rng_state(z['torch_rng']);torch.cuda.set_rng_state_all(z['cuda_rng']);start=z['update'];history=z['history'];elapsed=z['elapsed']
        print(json.dumps(dict(stage='resume',seed=a.seed,arm=a.arm,update=start)),flush=True)
    began=time.time();scroll=A5.load_scroll()
    def checkpoint(u,snap=False):
        state={k:v.detach().cpu().clone() for k,v in w.state_dict().items()}
        save(d/'state.pt',dict(contract_id=cid,update=u,world=state,optimizer=copy.deepcopy(opt.state_dict()),noise_rng=noise_rng.get_state(),
             torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),history=history,elapsed=elapsed+time.time()-began))
        if snap:save(d/f'pi_u{u:04d}.pt',dict(contract_id=cid,update=u,world=state,seed=a.seed,arm=a.arm,context_policy='native suffix16 / older row0'))
    if start==0:checkpoint(0,True)
    for u in range(start,a.stop_after):
        z=update(w,opt,c,scroll,tokens,labels,tape,u,a.arm,noise_rng)
        if (u+1)%25==0 or u==start:
            history.append(dict(update=u+1,**z,elapsed=elapsed+time.time()-began,peak_GiB=torch.cuda.max_memory_allocated()/2**30))
            print(json.dumps(history[-1]),flush=True)
        snap=u+1 in (500,1500,3000)
        if (u+1)%25==0 or snap or u+1==a.stop_after:checkpoint(u+1,snap)
    write(d/'training.json',dict(completed=a.stop_after==3000,update=a.stop_after,history=history,contract_id=cid,source_sha256=src))
    print(json.dumps(dict(stage='complete' if a.stop_after==3000 else 'stage_complete',update=a.stop_after,seed=a.seed,arm=a.arm)),flush=True)

if __name__=='__main__':run()
