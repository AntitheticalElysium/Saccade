"""New heads only, paired row tapes and fixed 10k budget; full restart state."""
from model import *
import argparse,copy,time
def data(seed):
    tape=load(ORI/'train_tape.pt');labels=load(POOL/'labels.pt');meta=json.loads((OUT/f'features_s{seed}.json').read_text());assert meta['complete']
    f={k:np.load(OUT/f'{k}_s{seed}.npy',mmap_mode='r') for k in ('belief','action_belief','after')};f.update({k:np.load(ORI/f'{k}.npy',mmap_mode='r') for k in ('current','successor')})
    act=labels['actions'][tape['row'],tape['start']+14];fit=torch.where(torch.tensor(np.asarray(tape['split'])=='FIT'))[0]
    return tape,meta,f,act,fit
def one(net,opt,arm,frames,scale,tape,act,ix,u,g):
    def t(k):return torch.from_numpy(np.array(frames[k][ix.numpy()])).float().cuda()
    current,after,belief,ha=t('current'),t('after'),t('belief'),t('action_belief');cond=(current,after,belief,ha,act[ix].cuda());target=(t('successor')-after)/scale
    opt.zero_grad();loss=objective(net,arm,cond,target,tape['weight'][ix].float().cuda(),g);assert torch.isfinite(loss);loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1,error_if_nonfinite=True)
    for p in opt.param_groups:p['lr']=1e-4*min(1,(u+1)/1000)
    opt.step();return float(loss.detach()),float(norm)
def run():
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True,choices=(1,2));p.add_argument('--arm',required=True,choices=('mean','edm'));p.add_argument('--stop-after',type=int,default=10000);a=p.parse_args();settings();assert 1<=a.stop_after<=10000
    tape,meta,frames,act,fit=data(a.seed);net=Head(a.seed).cuda().train();opt=torch.optim.AdamW(net.parameters(),lr=1e-4,weight_decay=.01)
    order=torch.Generator().manual_seed(2026101980+a.seed);noise=torch.Generator().manual_seed(2026101990+a.seed);torch.manual_seed(2026102000+a.seed);torch.cuda.manual_seed_all(2026102000+a.seed)
    d=OUT/f'training/s{a.seed}_{a.arm}';d.mkdir(parents=True,exist_ok=True);src=pins([*identities(),Path(__file__),HERE/'math.json',HERE/'mechanics.json',OUT/f'features_s{a.seed}.json',ORI/'train_tape.pt',ORI/'current.npy',ORI/'successor.npy',POOL/'labels.pt'])
    contract=dict(arm=a.arm,seed=a.seed,batch=32,updates=10000,scale=meta['scale'],parameters=sum(p.numel() for p in net.parameters()),source_sha256=src,initialization_digest=digest(net))
    cid=hashlib.sha256(json.dumps(contract,sort_keys=True).encode()).hexdigest()
    if (d/'contract.json').exists():assert json.loads((d/'contract.json').read_text())==contract
    else:write(d/'contract.json',contract)
    start=0;history=[];elapsed=0
    if (d/'state.pt').exists():
        z=load(d/'state.pt');assert z['contract_id']==cid;net.load_state_dict(z['head']);opt.load_state_dict(z['optimizer']);order.set_state(z['order']);noise.set_state(z['noise'])
        torch.set_rng_state(z['torch_rng']);torch.cuda.set_rng_state_all(z['cuda_rng']);start=z['update'];history=z['history'];elapsed=z['elapsed']
    began=time.time()
    def checkpoint(u,snap=False):
        state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()};save(d/'state.pt',dict(contract_id=cid,update=u,head=state,optimizer=copy.deepcopy(opt.state_dict()),
            order=order.get_state(),noise=noise.get_state(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),history=history,elapsed=elapsed+time.time()-began))
        if snap:save(d/f'head_u{u:05d}.pt',dict(contract_id=cid,update=u,head=state,arm=a.arm,seed=a.seed,scale=meta['scale']))
    if not start:checkpoint(0,True)
    for u in range(start,a.stop_after):
        ix=fit[torch.randint(len(fit),(32,),generator=order)];loss,norm=one(net,opt,a.arm,frames,meta['scale'],tape,act,ix,u,noise)
        if u==start or (u+1)%100==0:
            history.append(dict(update=u+1,loss=loss,gradient_norm=norm,elapsed=elapsed+time.time()-began,peak_GiB=torch.cuda.max_memory_allocated()/2**30));print(json.dumps(history[-1]),flush=True)
        snap=u+1 in (1000,4000,10000)
        if (u+1)%100==0 or snap or u+1==a.stop_after:checkpoint(u+1,snap)
    write(d/'training.json',dict(complete=a.stop_after==10000,update=a.stop_after,history=history,source_sha256=src));print(json.dumps(dict(stage='generation_training_complete',seed=a.seed,arm=a.arm,update=a.stop_after)),flush=True)
if __name__=='__main__':run()
