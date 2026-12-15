"""Factual warm-up and paired simulated visual histories on jointly trained worlds."""
import argparse
from importlib import import_module
import json
from pathlib import Path
import numpy as np
import torch
from saccade import model as M,data as D,train as T,gaze_rollout as GR,chooser as C
from .evaluate import model_for
from .live import CodedStream
from .train_arm import OUT,load

prefix=import_module('artifacts.experiments.20261211_linear_capacity.multi_draw').prefix
Direct=import_module('artifacts.experiments.20261211_linear_capacity.direct').DirectStream

@torch.no_grad()
def trial(m,cfg,ref,c,warm,base,seed,draw,real_outcome,policy,eye,head):
    dev=torch.device('cuda');store,cache,rec,carry,pred=base;bank=store.fork();den=m.denoiser;n=len(rec)
    gen=torch.Generator(device=dev);obgen=torch.Generator(device=dev);lookgen=torch.Generator(device=dev)
    out={k:[] for k in ('ref','rgb','reward','cont','end_draw','look','sampled_r')}
    tc=cfg['edm']['shortcut']['context_signal'];temp=torch.tensor(eye['settings']['temperature'],device=dev)
    shell=GR.Rollout(m,head,eye['mean'],eye['std'],temp,torch.ones((),device=dev),1,True)
    with T.autocast(dev,cfg):
        for t in range(warm,warm+32):
            s=slice(t,t+1);frame=c['frames'][:,s];pre=c['prev_action'][:,s]
            target,_=ref.periphery(frame);oldfix=c['fixation'][:,s]
            bank.read(c['position'][:,s],c['ts'][:,s],c['episode'][:,s],oldfix)
            memory=(m.belief.memory(pred),rec[:,None]);h=m.outcome.features(pred,None);rf=c['reward'][:,s];end=c['terminated'][:,s]
            obgen.manual_seed(seed+t+draw*77227+3771)
            rdraw=m.outcome.sample_reward(h,obgen)
            dead=torch.rand(rf.shape,device=dev,generator=obgen)>m.outcome.cont_logit(h,rdraw).sigmoid()
            out['reward'].append(m.outcome.reward_logp(h,rf)[:,0].float())
            out['cont'].append(torch.nn.functional.logsigmoid(torch.where(end,-1.,1.)*m.outcome.cont_logit(h,rf).float())[:,0])
            out['end_draw'].append(dead[:,0].float());out['sampled_r'].append(rdraw[:,0].float())
            def choose(p,v):
                lookgen.manual_seed(seed+draw*9983+t+12873)
                pc,vc=M.context_noise((p,v),tc/den.k_max,lookgen)
                code=torch.full_like(pre,M.shortcut_code(tc,den.k_max.bit_length()-1,den.k_max))
                physical=GR.current_tokens(den,GR.physical_base(den,pc,vc,memory[1],code,pre),memory[0],shell.rotary)
                x=GR.take_windows(physical,C.WIN.to(dev))
                with torch.autocast("cuda",enabled=False):
                    dist=GR.probabilities(head,x,eye['mean'],eye['std'],temp,shell.mixture)
                    u=torch.rand((n,1),device=dev,dtype=torch.float64,generator=lookgen)
                    ix=torch.searchsorted(dist.double().cumsum(-1),u).clamp_max(48)
                return C.CENTRES.to(dev)[ix]
            result=M.sample(den,[(81,den.inp[0].in_features),(9,den.inp[1].in_features),(den.inp[2].in_features,)],pre,memory,
                            oldfix,cache,cfg,gen.manual_seed(seed+t+draw*83479+3512),choose=choose if policy else None,place=bank)
            parts,fix=result if policy else (result,oldfix)
            out['look'].append(((fix[:,0,0]-1)*7+fix[:,0,1]-1).float())
            cache=M.context_pass(den,parts,pre,memory,fix,cache,cfg,gen.manual_seed(seed+t+draw*83479),place=bank)
            cells=torch.arange(63,device=dev).expand(n,1,-1)
            mean=m.pixels(m.tsp.predict(pred,parts[0],parts[2],cells),parts[2],cells)[0]
            real=frame.reshape(n,1,9,7,9,7,3).transpose(3,4).reshape(n,1,81,147)[:,:,:63].float()/127.5-1
            out['rgb'].append((mean.float()-real).square().flatten(1).mean(-1))
            out['ref'].append((parts[0][:,:,:63].float()-target[:,:,:63].float()).square().flatten(1).mean(-1))
            _,after=m.record.scan(m.record.input(parts[0]),c['first'][:,s],rec)
            emb=m.belief.percept_embed(M.Percept(*parts,fix),after)
            inp=m.belief.tokens(emb,rf if real_outcome else rdraw,end if real_outcome else dead,c['action'][:,s])
            y,carry=m.belief(inp,carry,backend='contiguous');pred=y[:,1:2];rec=after[:,0]
    return {k:torch.stack(v,1).cpu().numpy() for k,v in out.items()}

@torch.no_grad()
def main(mode,seed):
    torch.set_num_threads(2);cfg,m,ref=model_for(mode,seed)
    eye=load(OUT/f"train_{mode}_{seed}_96_16/eye.pt")
    eye={**eye,**{k:eye[k].cuda() for k in ('mean','std')}}
    head=GR.LookHead(2*m.denoiser.W).cuda().eval();head.load_state_dict(eye['candidate'])
    plans=json.load(open(OUT/'panels.json'))['panels']['replicate']['items'];rng=np.random.default_rng(75718)
    items=[plans[i] for i in rng.choice(len(plans),12,replace=False)]
    items=sorted(items,key=lambda x:x['length']);by={e.key:e for e in D.load_split(cfg)['monitor']};eps=[by[z['key']] for z in items]
    result={}
    dest=OUT/'dreams';dest.mkdir(exist_ok=True);filename=dest/f'{mode}_{seed}.npz'
    if filename.exists():return
    for start in range(0,len(eps),4):
        length=min(z['length'] for z in items[start:start+4]);warm=length-32
        fixes=D.fixation_prior(np.random.default_rng(88291+start),(4,length))
        src=[[(i+start,i+1,t,*fixes[i,t]) for t in range(length)] for i in range(4)]
        c=T.tensors(D.gather(eps,src,sensor=cfg['memory']['sensor']),torch.device('cuda'))
        stream_type={'ridge':M.PlaceStream,'orthogonal':Direct,'mub_min':CodedStream,'balanced_min':CodedStream}[mode]
        base=prefix(m,cfg,c,warm,stream_type,70139+start)
        for draw in range(4):
            for kind,actual,gaze in [('fixed',True,False),('own',False,True)]:
                obs=trial(m,cfg,ref,c,warm,base,70139+start,draw,actual,gaze,eye,head)
                for k,v in obs.items():result.setdefault(f'{kind}_{draw}_{k}',[]).append(v)
        result.setdefault('actual_end',[]).append(c['terminated'][:,warm:].cpu().numpy())
        result.setdefault('warm',[]).append(np.full(4,warm))
        print(mode,seed,start+4,flush=True)
    np.savez_compressed(filename,episodes=np.array([e.key for e in eps]),**{k:np.concatenate(v) for k,v in result.items()})
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('mode');a.add_argument('seed',type=int);main(**vars(a.parse_args()))
