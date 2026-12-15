"""Small outcome readers on fixed TRAIN tapes; world/encoder never optimized."""
import os
os.environ.setdefault('TRITON_F32_DEFAULT','ieee')
import gc,json,time,copy
import numpy as np
import torch
from torch.nn import functional as F
from binary_metrics import roc_auc_score,average_precision_score,checks as metric_checks
from common import *
import sys
sys.path.insert(0,str(ROOT))
from d4mj.config import config_from_dict
from d4mj.agent import _distribution_loss
from d4mj.train import autocast_context,_phase_balance

def batch(indices,route,tape,current,successor,belief):
    ix=indices.numpy();state=torch.from_numpy(np.array((successor if route=='post' else current)[ix])).cuda().float()
    if route=='root':history=action_history(tape['action'][indices].cuda())
    else:history=torch.from_numpy(np.array(belief[ix])).cuda().float()
    return state,history

@torch.no_grad()
def predict(reader,indices,route,tape,current,successor,belief,config):
    logits=[];rewards=[];ce=[]
    for ix in indices.split(128):
        state,h=batch(ix,route,tape,current,successor,belief)
        with autocast_context(config):r,c=reader(state,h)
        logits.append(c.cpu());rewards.append(decode_reward(r,reader.centers).cpu())
        ce.append(_distribution_loss(r,tape['reward'][ix].cuda(),reader.centers).cpu())
    return dict(logit_alive=torch.cat(logits),reward=torch.cat(rewards),reward_CE=torch.cat(ce))

def calibrate(logit,y,weight):
    # Native continuation is an alive probability. Calibration sees CAL TRAIN only.
    x=logit.double();y=y.double();weight=weight.double();parameter=torch.zeros(2,dtype=torch.float64,requires_grad=True)
    opt=torch.optim.LBFGS([parameter],lr=1,max_iter=100,tolerance_grad=1e-10,tolerance_change=1e-12,line_search_fn='strong_wolfe')
    def closure():
        opt.zero_grad();scale=parameter[0].exp().clamp(.05,20);offset=parameter[1].clamp(-20,20)
        objective=(F.binary_cross_entropy_with_logits(scale*x+offset,y,reduction='none')*weight).sum()/weight.sum()
        objective=objective+1e-3*(parameter[0].square()+parameter[1].square());objective.backward();return objective
    opt.step(closure)
    return dict(scale=float(parameter[0].detach().exp().clamp(.05,20)),intercept=float(parameter[1].detach().clamp(-20,20)),
        fit_split='CAL, world TRAIN episodes only',regularizer=.001,bounds=dict(scale=[.05,20],intercept=[-20,20]))

def metrics(pred,ix,tape,cal):
    dead=tape['dead'][ix].numpy().astype(bool);w=tape['weight'][ix].double();y=(~tape['dead'][ix]).double()
    results={}
    for label,scale,offset in [('raw',1.,0.),('calibrated',cal['scale'],cal['intercept'])]:
        z=pred['logit_alive'].double()*scale+offset;p=torch.sigmoid(z);d=(1-p).numpy()
        results[label]=dict(Brier=float(((p-y).square()*w).sum()/w.sum()),
            NLL=float((F.binary_cross_entropy_with_logits(z,y,reduction='none')*w).sum()/w.sum()),
            death_AUROC=float(roc_auc_score(dead,d,sample_weight=w.numpy())),
            death_AP=float(average_precision_score(dead,d,sample_weight=w.numpy())),
            predicted_death=float(((1-p)*w).sum()/w.sum()))
    results.update(examples=len(ix),episodes=len({tape['episode_id'][int(i)] for i in ix}),sampled_deaths=int(dead.sum()),
        weighted_death_rate=float((tape['dead'][ix].double()*w).sum()/w.sum()),
        reward_CE=float((pred['reward_CE'].double()*w).sum()/w.sum()),
        canonical_reward_MAE=float(((pred['reward']-tape['reward'][ix]).double().abs()*w).sum()/w.sum()),
        canonical_reward_MSE=float(((pred['reward']-tape['reward'][ix]).double().square()*w).sum()/w.sum()),
        observed_reward_min=float(tape['reward'][ix].min()),observed_reward_max=float(tape['reward'][ix].max()))
    return results

def run():
    torch.set_num_threads(4);assert json.loads((OUT/'features_complete.json').read_text())['complete'];metric_checks()
    config=config_from_dict(load(ROOT/'artifacts/lewm_m4_canonical/raw/bridge/step-002000.pt')['config'])
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    tape=load(OUT/'train_tape.pt');indices={key:torch.tensor([i for i,s in enumerate(tape['split']) if s==key]) for key in ('FIT','CAL','AUDIT')}
    current=np.load(OUT/'current.npy',mmap_mode='r');successor=np.load(OUT/'successor.npy',mmap_mode='r')
    cp=load(CHECKPOINTS['D_parent_ref']);readout={k.removeprefix('readout.'):v for k,v in cp['world'].items() if k.startswith('readout.')}
    assert all(all(torch.equal(load(path)['world']['readout.'+k],v) for k,v in readout.items()) for path in CHECKPOINTS.values())
    del cp;common=pins([HERE/'fit_gpu.py',HERE/'binary_metrics.py',HERE/'CONTEXT_AMENDMENT.md',HERE/'REWARD_AMENDMENT.md',
        *implementation_inputs(),OUT/'train_tape.pt',OUT/'data_complete.json'])
    allnames=[]
    for name in ('root_control',*NAMES):
        if name!='root_control':assert sha(OUT/f'belief_{name}.npy')==json.loads((OUT/f'features_{name}.json').read_text())['features_sha256']
        belief=None if name=='root_control' else np.load(OUT/f'belief_{name}.npy',mmap_mode='r')
        source={**common,**(pins([OUT/f'features_{name}.json',CHECKPOINTS[name]]) if name!='root_control' else {})}
        for route in (('root',) if name=='root_control' else ('post','belief')):
            for seed in READER_SEEDS:
                key=f'{name}_{route}_r{seed}';dest=OUT/f'head_{key}.pt';allnames.append(key)
                if dest.exists():assert load(dest)['source_sha256']==source;continue
                torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
                reader=OutcomeReader(config,readout).cuda().train();initial=digest(reader)
                opt=torch.optim.AdamW(reader.parameters(),lr=1e-3,weight_decay=.01,betas=(.9,.999),eps=1e-8)
                order=torch.Generator().manual_seed(2026101810+seed);balance={};history=[];tick=time.time()
                torch.cuda.reset_peak_memory_stats()
                for update in range(2000):
                    ix=indices['FIT'][torch.randint(len(indices['FIT']),(128,),generator=order)]
                    state,h=batch(ix,route,tape,current,successor,belief);weight=tape['weight'][ix].cuda()
                    reward=tape['reward'][ix].cuda();alive=(~tape['dead'][ix]).float().cuda()
                    with autocast_context(config):
                        r,c=reader(state,h)
                        parts=dict(reward=(_distribution_loss(r,reward,reader.centers)*weight).mean(),
                            continuation=(F.binary_cross_entropy_with_logits(c,alive,reduction='none')*weight).mean())
                        loss=_phase_balance(parts,balance,.99)
                    assert torch.isfinite(loss);opt.zero_grad(set_to_none=True);loss.backward()
                    norm=torch.nn.utils.clip_grad_norm_(reader.parameters(),1.0);assert torch.isfinite(norm);opt.step()
                    if update==0 or (update+1)%250==0:
                        row=dict(update=update+1,reward_CE=float(parts['reward'].detach()),continuation_BCE=float(parts['continuation'].detach()),
                            gradient_norm=float(norm),seconds=round(time.time()-tick,1));history.append(row)
                        print(json.dumps(dict(stage='reader_fit',name=key,**row)),flush=True)
                reader.eval();calpred=predict(reader,indices['CAL'],route,tape,current,successor,belief,config)
                calibration=calibrate(calpred['logit_alive'],(~tape['dead'][indices['CAL']]).float(),tape['weight'][indices['CAL']])
                auditpred=predict(reader,indices['AUDIT'],route,tape,current,successor,belief,config)
                report=metrics(auditpred,indices['AUDIT'],tape,calibration)
                result=dict(complete=True,name=name,route=route,reader_seed=seed,reader={k:v.detach().cpu() for k,v in reader.state_dict().items()},
                    config=load(ROOT/'artifacts/lewm_m4_canonical/raw/bridge/step-002000.pt')['config'],
                    calibration=calibration,AUDIT=report,history=history,initial_reader_digest=initial,
                    final_reader_digest=digest(reader),parameter_count=sum(p.numel() for p in reader.parameters()),
                    training_updates=2000,world_training=False,policy_training=False,source_sha256=source,
                    seconds=time.time()-tick,peak_gpu_allocated_GiB=torch.cuda.max_memory_allocated()/2**30)
                save(dest,result);save(OUT/f'audit_predictions_{key}.pt',dict(predictions=auditpred,indices=indices['AUDIT'],calibration=calibration,
                    head_sha256=sha(dest)))
                write(OUT/f'head_{key}.json',{k:v for k,v in result.items() if k not in ('reader','config')})
                print(json.dumps(dict(stage='reader_complete',name=key,AUDIT=report,seconds=time.time()-tick)),flush=True)
                del reader,opt,result,r,c,state,h;gc.collect();torch.cuda.empty_cache()
    write(OUT/'heads_complete.json',dict(complete=True,heads=allnames,source_sha256=common))

if __name__=='__main__':run()
