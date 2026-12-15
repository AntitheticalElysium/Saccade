"""Fixed post-state reward-only probe control; no world or continuation training."""
import os
os.environ.setdefault('TRITON_F32_DEFAULT','ieee')
import gc,json,time,sys
import torch
from common import *
sys.path.insert(0,str(ROOT))
from fit_gpu import batch,predict
from d4mj.config import config_from_dict
from d4mj.agent import _distribution_loss
from d4mj.train import autocast_context,_phase_balance

def run():
    torch.set_num_threads(4);assert json.loads((OUT/'heads_complete.json').read_text())['complete']
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    config=config_from_dict(load(ROOT/'artifacts/lewm_m4_canonical/raw/bridge/step-002000.pt')['config'])
    t=load(OUT/'train_tape.pt');fit=torch.tensor([i for i,s in enumerate(t['split']) if s=='FIT']);audit=torch.tensor([i for i,s in enumerate(t['split']) if s=='AUDIT'])
    current=np.load(OUT/'current.npy',mmap_mode='r');successor=np.load(OUT/'successor.npy',mmap_mode='r')
    parent=load(CHECKPOINTS['D_parent_ref'])['world'];initial={k.removeprefix('readout.'):v for k,v in parent.items() if k.startswith('readout.')}
    common=pins([HERE/'reward_only_gpu.py',HERE/'READER_ADEQUACY_AMENDMENT.md',HERE/'fit_gpu.py',*implementation_inputs(),OUT/'train_tape.pt'])
    keys=[]
    for name in NAMES:
        belief=np.load(OUT/f'belief_{name}.npy',mmap_mode='r');source={**common,**pins([OUT/f'features_{name}.json',CHECKPOINTS[name]])}
        for seed in READER_SEEDS:
            key=f'{name}_r{seed}';keys.append(key);dest=OUT/f'reward_only_{key}.pt'
            if dest.exists():assert load(dest)['source_sha256']==source;continue
            torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);reader=OutcomeReader(config,initial).cuda().train();before=digest(reader)
            joint=load(OUT/f'head_{name}_post_r{seed}.pt');assert before==joint['initial_reader_digest']
            opt=torch.optim.AdamW(reader.parameters(),lr=1e-3,weight_decay=.01,betas=(.9,.999),eps=1e-8)
            order=torch.Generator().manual_seed(2026101810+seed);balance={};history=[];tick=time.time()
            for u in range(2000):
                ix=fit[torch.randint(len(fit),(128,),generator=order)];s,h=batch(ix,'post',t,current,successor,belief)
                w=t['weight'][ix].cuda();y=t['reward'][ix].cuda()
                with autocast_context(config):
                    r,_=reader(s,h);ce=(_distribution_loss(r,y,reader.centers)*w).mean();objective=_phase_balance({'reward':ce},balance,.99)
                opt.zero_grad(set_to_none=True);objective.backward();norm=torch.nn.utils.clip_grad_norm_(reader.parameters(),1.0);assert torch.isfinite(norm);opt.step()
                if u==0 or (u+1)%500==0:
                    row=dict(update=u+1,reward_CE=float(ce.detach()),gradient_norm=float(norm),seconds=time.time()-tick);history.append(row)
                    print(json.dumps(dict(stage='reward_only_fit',name=key,**row)),flush=True)
            reader.eval();pred=predict(reader,audit,'post',t,current,successor,belief,config);w=t['weight'][audit].double();y=t['reward'][audit].double()
            report=dict(reward_CE=float((pred['reward_CE'].double()*w).sum()/w.sum()),
                canonical_reward_MSE=float(((pred['reward'].double()-y).square()*w).sum()/w.sum()),
                canonical_reward_MAE=float(((pred['reward'].double()-y).abs()*w).sum()/w.sum()),
                zero_reward_MSE=float((y.square()*w).sum()/w.sum()),examples=len(audit),episodes=len({t['episode_id'][int(i)] for i in audit}))
            result=dict(complete=True,name=name,reader_seed=seed,route='post_reward_only',reader={k:v.detach().cpu() for k,v in reader.state_dict().items()},
                initial_reader_digest=before,final_reader_digest=digest(reader),history=history,AUDIT=report,
                training_updates=2000,continuation_trained=False,world_training=False,source_sha256=source,seconds=time.time()-tick)
            save(dest,result);write(OUT/f'reward_only_{key}.json',{k:v for k,v in result.items() if k!='reader'})
            print(json.dumps(dict(stage='reward_only_complete',name=key,AUDIT=report)),flush=True)
            del reader,opt,result;gc.collect();torch.cuda.empty_cache()
    write(OUT/'reward_only_complete.json',dict(complete=True,heads=keys,source_sha256=common))

if __name__=='__main__':run()
