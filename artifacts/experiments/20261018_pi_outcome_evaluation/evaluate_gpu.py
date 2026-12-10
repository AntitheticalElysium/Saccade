"""Frozen D/plain-PI futures with TRAIN-fitted native outcome readers."""
import os
os.environ.setdefault('TRITON_F32_DEFAULT','ieee')
import gc,json,time
import torch
from torch.nn import functional as F
from common import *
import dv16 as DV
import direct_train as BT
import direct_model as DM
import transport_model as TM
from d4mj.train import autocast_context

def load_readers(name,config):
    readers={};metadata={};paths=[]
    # The readout state is immediately replaced by each fitted reader checkpoint.
    cp=load(CHECKPOINTS[name]);initial={k.removeprefix('readout.'):v for k,v in cp['world'].items() if k.startswith('readout.')}
    for route in ROUTES:
        parent='root_control' if route=='root' else name
        for seed in READER_SEEDS:
            path=OUT/f'head_{parent}_{route}_r{seed}.pt';x=load(path);key=f'{route}_r{seed}'
            r=OutcomeReader(config,initial).cuda().eval();r.load_state_dict(x['reader'])
            assert digest(r)==x['final_reader_digest']
            readers[key]=r;metadata[key]=dict(calibration=x['calibration'],head_sha256=sha(path),reader_digest=x['final_reader_digest'])
            paths.append(path)
    return readers,metadata,paths

def load_reward_only(name,config):
    readers={};metadata={};paths=[]
    for seed in READER_SEEDS:
        path=OUT/f'reward_only_{name}_r{seed}.pt';x=load(path);assert not x['continuation_trained']
        state={k.removeprefix('readout.'):v for k,v in x['reader'].items() if k.startswith('readout.')}
        reader=OutcomeReader(config,state).cuda().eval();reader.load_state_dict(x['reader']);assert digest(reader)==x['final_reader_digest']
        key=f'r{seed}';readers[key]=reader;metadata[key]=dict(head_sha256=sha(path),reader_digest=x['final_reader_digest'],continuation_used=False);paths.append(path)
    return readers,metadata,paths

def noise_tape(root):
    g=torch.Generator().manual_seed(2026101811+root);noise=[];gumbel=[]
    for k in range(16):
        T=16
        noise.append(DM.draw_noise((8,T),g)[0]);gumbel.append(TM.draw_gumbel((8,T),g)[0])
    return noise,gumbel

def health_reader():
    p=ROOT/'artifacts/eda/oracle_v1/snap_bank_readers.pt';head=load(p)['heads']['hud']
    mu=head['mu'].cuda();sd=head['sd'].cuda();w=head['w'].double().cuda()
    def read(x):
        z=((x[:,63:].flatten(1).float()-mu)/sd).double()
        return (z@w[:-1,0]+w[-1,0]).float()
    return read,p

@torch.no_grad()
def direct_root_control(dev,readers,config):
    # One identical computation for the shared no-world H1 control. World rollout
    # batch sizes differ (D17, PI68), which must not redefine the control.
    state=dev['tokens'][:,-1,None].expand(-1,17,-1,-1).reshape(-1,81,192)
    actions=torch.arange(17).repeat(200);result={}
    for seed in READER_SEEDS:
        key=f'root_r{seed}';reader=readers[key];logits=[];reward=[];probability=[]
        for i in range(0,len(state),128):
            s=state[i:i+128].float().cuda();h=action_history(actions[i:i+128].cuda())
            with autocast_context(config):r,c=reader(s,h)
            logits.append(c.cpu());reward.append(decode_reward(r,reader.centers).cpu());probability.append(r.softmax(-1).cpu())
        result[key]=dict(logit_alive=torch.cat(logits).reshape(200,17),reward=torch.cat(reward).reshape(200,17),
            reward_probability=torch.cat(probability).reshape(200,17,-1))
    return result

@torch.no_grad()
def run():
    torch.set_num_threads(4);torch.manual_seed(20261018);config=BT.settings()
    assert json.loads((OUT/'heads_complete.json').read_text())['complete']
    assert json.loads((OUT/'reward_only_complete.json').read_text())['complete']
    dev=load(OUT/'dev.pt');actual=load(OUT/'real_h1_tokens.pt')['tokens'];actual_reward=load(OUT/'real_reward_tokens.pt')['tokens'];health,health_path=health_reader()
    warm=load(OUT/'context15_tokens.pt')['tokens'];warm_actions=load(OUT/'context15.pt')['led'];assert torch.equal(warm[:,-8:],dev['tokens'])
    from decision_proxies import hud_health
    bank=load(health_path);native=hud_health(dev['tokens'][:2,-1].float(),bank['heads']['hud'])
    parity=float((native-health(dev['tokens'][:2,-1].float().cuda()).cpu()).abs().max());assert parity<1e-6
    common=pins([HERE/'evaluate_gpu.py',HERE/'EXECUTION.md',HERE/'REWARD_AMENDMENT.md',HERE/'CONTEXT_AMENDMENT.md',HERE/'READER_ADEQUACY_AMENDMENT.md',*implementation_inputs(),
        OUT/'dev.pt',OUT/'context15_tokens.pt',OUT/'context15.pt',OUT/'real_h1_tokens.pt',OUT/'real_reward_tokens.pt',OUT/'reward_dev.pt',health_path])
    for name in NAMES:
        final=OUT/f'evaluation_{name}.pt';world=DV.load_world(*DV.WORLDS[name][:2]);before=digest(world)
        assert all(not m.training for m in world.modules());assert not any(isinstance(m,torch.nn.modules.batchnorm._BatchNorm) for m in world.modules())
        readers,metadata,paths=load_readers(name,config);reward_readers,reward_meta,reward_paths=load_reward_only(name,config)
        sources={**common,**pins([CHECKPOINTS[name],*paths,*reward_paths])}
        if final.exists():assert load(final)['source_sha256']==sources;del world,readers;continue
        M=1 if name=='D_parent_ref' else 8
        direct=direct_root_control(dev,readers,config)
        outputs={key:dict(logit_alive=torch.empty(200,17,M,16),reward=torch.empty(200,17,M,16)) for key in readers}
        real={f'post_r{s}':dict(logit_alive=torch.empty(200,17),reward=torch.empty(200,17)) for s in READER_SEEDS}
        reward_h1={key:torch.zeros(200,17,config.bins) for key in readers}
        real_fork={f'post_r{s}':dict(logit_alive=torch.empty(200,17),reward=torch.empty(200,17),
            reward_probability=torch.empty(200,17,config.bins)) for s in READER_SEEDS}
        cold={key:dict(logit_alive=torch.empty(200,17,M),reward=torch.empty(200,17,M)) for key in readers}
        reward_only={key:dict(reward=torch.empty(200,17,M),reward_probability=torch.zeros(200,17,config.bins),
            real_reward=torch.empty(200,17),real_probability=torch.empty(200,17,config.bins)) for key in reward_readers}
        hp=torch.empty(200,17,M,16);times=[];start=0;progress=OUT/f'evaluation_{name}_progress.pt'
        if progress.exists():
            old=load(progress);assert old['source_sha256']==sources;start=old['done'];times=old['times']
            for key in outputs:
                for metric in outputs[key]:outputs[key][metric][:start]=old['outputs'][key][metric]
            for key in real:
                for metric in real[key]:real[key][metric][:start]=old['real_post_H1'][key][metric]
                for metric in real_fork[key]:real_fork[key][metric][:start]=old['real_fork_post_H1'][key][metric]
            for key in reward_h1:reward_h1[key][:start]=old['reward_H1_mixture'][key]
            for key in cold:
                for metric in cold[key]:cold[key][metric][:start]=old['cold8_H1'][key][metric]
            for key in reward_only:
                for metric in reward_only[key]:reward_only[key][metric][:start]=old['reward_only_H1'][key][metric]
            hp[:start]=old['health'];del old
        torch.cuda.reset_peak_memory_stats();total=time.time()
        for ri in range(start,200):
            r=dev['roots'][ri];noise,gumbel=noise_tape(ri)
            torch.cuda.synchronize();tick=time.perf_counter()
            for lo in range(0,M,4):
                hi=min(M,lo+4);n=hi-lo;count=17*n
                past=warm[ri].float().cuda();hist=[past[j][None].expand(count,-1,-1) for j in range(15)]
                full=torch.stack([torch.cat([warm_actions[ri,1:],torch.tensor([a]),r['rec']]) for a in range(17)]).repeat_interleave(n,0).cuda()
                # Cheap8-frame one-step control; root's chance noise matches warm row14.
                cx=dev['tokens'][ri].float().cuda()[None].expand(count,-1,-1,-1)
                cf=torch.cat([cx,torch.zeros_like(cx[:,:1])],1)
                ca=F.pad(torch.stack([torch.cat([r['led'][1:8],torch.tensor([a])]) for a in range(17)]).repeat_interleave(n,0).cuda(),(0,1))
                with autocast_context(config):
                    cb,ch=world.backbone_full(cf,ca)
                    if M==1:cn=F.layer_norm(world.reference(cf,ca,cb,ch)[:,7].float(),(192,))
                    else:cn=world.complete(cf,ca,cb,ch,noise[0][lo:hi,7:].repeat(17,1,1,1).cuda(),gumbel[0][lo:hi,7:].repeat(17,1,1,1).cuda())[0][:,7].float()
                for key,reader in readers.items():
                    route=key.split('_r')[0]
                    if route=='root':
                        cold[key]['logit_alive'][ri,:,lo:hi]=direct[key]['logit_alive'][ri,:,None].expand(-1,n)
                        cold[key]['reward'][ri,:,lo:hi]=direct[key]['reward'][ri,:,None].expand(-1,n)
                    else:
                        state=cn if route=='post' else cx[:,-1]
                        with autocast_context(config):cr,cc=reader(state.half().float(),cb[:,7].half().float())
                        cold[key]['logit_alive'][ri,:,lo:hi]=cc.reshape(17,n).cpu()
                        cold[key]['reward'][ri,:,lo:hi]=decode_reward(cr,reader.centers).reshape(17,n).cpu()
                del cx,cf,ca,cb,ch,cn
                for k in range(16):
                    Lall=len(hist);begin=max(0,Lall-15);ctx=torch.stack(hist[begin:],1);L=ctx.shape[1]
                    frames=torch.cat([ctx,torch.zeros_like(ctx[:,:1])],1);actions=F.pad(full[:,begin:Lall],(0,1))
                    with autocast_context(config):
                        b,a=world.backbone_full(frames,actions)
                        if M==1:nxt=F.layer_norm(world.reference(frames,actions,b,a)[:,L-1].float(),(192,))
                        else:
                            z=noise[k][lo:hi].repeat(17,1,1,1).cuda();g=gumbel[k][lo:hi].repeat(17,1,1,1).cuda()
                            nxt=world.complete(frames,actions,b,a,z,g)[0][:,L-1].float()
                    h=b[:,L-1].half().float();cur=ctx[:,-1].half().float();post=nxt.half().float()
                    ah=action_history(actions[:,L-1])
                    for key,reader in readers.items():
                        route=key.split('_r')[0];state=post if route=='post' else cur;history=ah if route=='root' else h
                        if route=='root' and k==0:
                            outputs[key]['logit_alive'][ri,:,lo:hi,k]=direct[key]['logit_alive'][ri,:,None].expand(-1,n)
                            outputs[key]['reward'][ri,:,lo:hi,k]=direct[key]['reward'][ri,:,None].expand(-1,n)
                            reward_h1[key][ri]+=n*direct[key]['reward_probability'][ri]
                        else:
                            with autocast_context(config):rr,cc=reader(state,history)
                            outputs[key]['logit_alive'][ri,:,lo:hi,k]=cc.reshape(17,n).cpu()
                            outputs[key]['reward'][ri,:,lo:hi,k]=decode_reward(rr,reader.centers).reshape(17,n).cpu()
                            if k==0:reward_h1[key][ri]+=rr.softmax(-1).reshape(17,n,config.bins).sum(1).cpu()
                        if k==0 and lo==0 and route=='post':
                            observed=actual[ri].float().cuda();root_history=h.reshape(17,n,81,256)[:,0]
                            with autocast_context(config):or_,oc=reader(observed,root_history)
                            real[key]['logit_alive'][ri]=oc.cpu();real[key]['reward'][ri]=decode_reward(or_,reader.centers).cpu()
                            fork_state=actual_reward[ri].float().cuda()
                            with autocast_context(config):fr_,fc=reader(fork_state,root_history)
                            real_fork[key]['logit_alive'][ri]=fc.cpu();real_fork[key]['reward'][ri]=decode_reward(fr_,reader.centers).cpu()
                            real_fork[key]['reward_probability'][ri]=fr_.softmax(-1).cpu()
                    if k==0:
                        for key,reader in reward_readers.items():
                            with autocast_context(config):rr,_=reader(post,h)
                            reward_only[key]['reward'][ri,:,lo:hi]=decode_reward(rr,reader.centers).reshape(17,n).cpu()
                            reward_only[key]['reward_probability'][ri]+=rr.softmax(-1).reshape(17,n,config.bins).sum(1).cpu()
                            if lo==0:
                                fork_state=actual_reward[ri].float().cuda();root_history=h.reshape(17,n,81,256)[:,0]
                                with autocast_context(config):tr,_=reader(fork_state,root_history)
                                reward_only[key]['real_reward'][ri]=decode_reward(tr,reader.centers).cpu()
                                reward_only[key]['real_probability'][ri]=tr.softmax(-1).cpu()
                    hp[ri,:,lo:hi,k]=health(post).reshape(17,n).cpu();hist.append(nxt)
            for key in reward_h1:reward_h1[key][ri]/=M
            for key in reward_only:reward_only[key]['reward_probability'][ri]/=M
            torch.cuda.synchronize();times.append(time.perf_counter()-tick)
            if (ri+1)%10==0 or ri==0:
                save(progress,dict(done=ri+1,outputs={key:{metric:v[:ri+1].clone() for metric,v in fields.items()} for key,fields in outputs.items()},
                    real_post_H1={key:{metric:v[:ri+1].clone() for metric,v in fields.items()} for key,fields in real.items()},
                    real_fork_post_H1={key:{metric:v[:ri+1].clone() for metric,v in fields.items()} for key,fields in real_fork.items()},
                    reward_H1_mixture={key:v[:ri+1].clone() for key,v in reward_h1.items()},
                    cold8_H1={key:{metric:v[:ri+1].clone() for metric,v in fields.items()} for key,fields in cold.items()},
                    reward_only_H1={key:{metric:v[:ri+1].clone() for metric,v in fields.items()} for key,fields in reward_only.items()},
                    health=hp[:ri+1].clone(),times=times,source_sha256=sources))
                print(json.dumps(dict(stage='outcome_rollout',name=name,done=ri+1,total=200,seconds=round(time.time()-total,1),last_root_seconds=round(times[-1],3))),flush=True)
        assert before==digest(world) and sha(CHECKPOINTS[name])==sources[str(CHECKPOINTS[name].relative_to(ROOT))]
        assert all(digest(readers[k])==metadata[k]['reader_digest'] for k in readers)
        assert all(digest(reward_readers[k])==reward_meta[k]['reader_digest'] for k in reward_readers)
        result=dict(complete=True,name=name,M=M,outputs=outputs,real_post_H1=real,real_fork_post_H1=real_fork,
            reward_H1_mixture=reward_h1,reward_only_H1=reward_only,reward_only_metadata=reward_meta,cold8_H1=cold,health=hp,reader_metadata=metadata,direct_root_H1=direct,
            real_context=15,cold_context_control='8-frameH1 only, same current noise draw; native time position also differs',
            source_sha256=sources,world_digest_before=before,world_digest_after=digest(world),BN_modules=0,
            health_reader_max_abs=parity,timing=dict(per_root_seconds=times,total_rollout_seconds=sum(times),
                peak_gpu_allocated_GiB=torch.cuda.max_memory_allocated()/2**30,
                scope='native world + six outcome readers + HUD reader + transfers; excludes source load, encoder and disk writes; not actor training'),
            RNG=dict(seed_base=2026101811,root_seed='base + fixed root index',common_across_actions_and_PI_seeds=True,full8_sample_tape_before_microbatch=True),
            torch_version=torch.__version__,GPU=torch.cuda.get_device_name())
        save(final,result);write(OUT/f'evaluation_{name}.json',{k:v for k,v in result.items() if k not in ('outputs','real_post_H1','real_fork_post_H1','reward_H1_mixture','reward_only_H1','cold8_H1','health','direct_root_H1')})
        print(json.dumps(dict(stage='outcome_rollout_complete',name=name,seconds=sum(times))),flush=True)
        del world,readers,reward_readers,outputs,real,hp,b,a,nxt,hist;gc.collect();torch.cuda.empty_cache()
    write(OUT/'evaluation_complete.json',dict(complete=True,names=list(NAMES),source_sha256=common))

if __name__=='__main__':run()
