"""Exact due/delayed clock controls under the two frozen Craftax continuations."""
import json

import numpy as np
import torch

from saccade import data as D, model as M

from .craftax_pairs import CHECKPOINTS,EXP,HERE,L,geometry,load

SOURCE=EXP/'20261115_f61_dissection/run/schedule'


def repeat(a):
    return torch.cat([a,a],0)


@torch.inference_mode()
def read(model,cfg,row,slot,seed):
    q=int(row['end']);n=len(row['prefix_frames']);h=n+q+1
    frames=np.concatenate([np.repeat(row['prefix_frames'][None],2,0),row['frames'][:,:q+1]],1)
    actions=np.concatenate([row['prefix_actions'],np.zeros(q+1,dtype=np.int64)])
    a=torch.from_numpy(np.tile(actions,(2,1))).long()
    rewards=torch.from_numpy(np.column_stack([np.repeat(np.r_[0.,row['prefix_reward']][None],2,0),row['reward'][:,:q]])).float()
    done=torch.from_numpy(np.column_stack([np.repeat(np.r_[False,row['prefix_term']][None],2,0),row['term'][:,:q]])).bool()
    look=torch.from_numpy(np.tile(D.fixation_prior(np.random.default_rng(seed),(h+1,))[None],(2,1,1))).long()
    attn=model.denoiser
    obs=model.perception(torch.from_numpy(frames),look[:,:-1])
    rin,state=model.record.scan(model.record.input(*obs.parts()[:2],obs.fix),torch.zeros(2,h,dtype=torch.bool),model.record.zero(2))
    belief,_=model.belief(model.belief.tokens(model.belief.percept_embed(obs,state),rewards,done,a),model.belief.initial(2))
    prior=torch.cat([torch.zeros_like(belief[:,:1]),belief[:,1::2][:,:-1]],1)
    memory=model.belief.memory(prior)
    previous=torch.cat([a.new_full((2,1),-1),a[:,:-1]],1)
    cache=attn.new_cache()
    rng=torch.Generator().manual_seed(seed+17)
    lambda_noise=cfg['edm']['shortcut']['context_signal']/attn.k_max
    for t in range(h-8,h):
        z=tuple(toks[:,t:t+1] for toks in obs.parts())
        noisy=tuple((1-lambda_noise)*repeat(torch.randn(tok[0:1].shape,generator=rng))+lambda_noise*tok for tok in z)
        cache=M.context_pass(attn,z,previous[:,t:t+1],(memory[:,t:t+1],rin[:,t:t+1]),obs.fix[:,t:t+1],cache,cfg,prepared=noisy)
    shape=[z.shape[2:] for z in obs.parts()]
    p=repeat(torch.randn((1,1,*shape[0]),generator=rng));v=repeat(torch.randn((1,1,*shape[2]),generator=rng))
    g=torch.zeros(2,1,*shape[1]);new_a=a.new_zeros((2,1));fx=look[:,-1:]
    mem=(model.belief.memory(belief[:,-1:]),state[:,-1:])
    # Geometry expects the invariant/delayed branch before the due branch.
    target=model.perception(torch.from_numpy(row['frames'][::-1,q+1].copy()),fx.flip(0)[:,0])
    ladder,k,d=M.shortcut_ladder(cfg)
    ceiling=cfg['perception']['periphery']['tanh_clamp']
    result=[]
    for signal,tau in ladder:
        code=torch.full_like(new_a,M.shortcut_code(signal,k,attn.k_max))
        z,_=attn.step((p,g,v),code,new_a,mem,fx,cache)
        estimate=z[0][:,0].flip(0)
        # Four repeats are required by the geometry helper. The report stores one common-noise draw.
        score=geometry(estimate.repeat_interleave(L.DRAWS,0),target,[slot])
        result.append({key:val[0] for key,val in score.items()})
        p=p+(z[0].float().clamp(-ceiling,ceiling)-p)/(1-tau)*d
        v=v+(z[2].float().clamp(-ceiling,ceiling)-v)/(1-tau)*d
    return result


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    M.FunctionalMamba3.forward=L.mamba3_cpu
    cohorts={k:torch.load(SOURCE/f'{k}_bank.pt',map_location='cpu',weights_only=False) for k in ('energy','hunger')}
    out={}
    for tag,path in CHECKPOINTS.items():
        model,cfg=load(path)
        out[tag]={}
        for i,(cohort,slot) in enumerate((('energy',66),('hunger',64))):
            rows=[]
            idx=np.random.default_rng(31179).choice(len(cohorts[cohort]),16,replace=False)
            for j in idx:
                entry=cohorts[cohort][j]
                stages=read(model,cfg,entry,slot,int(313600+100*i+j))
                rows.append(dict(case=int(j),episode=entry['e'],stages=stages))
            out[tag][cohort]=rows
            print(tag,cohort,round(float(np.mean([r['stages'][-1]['action_gap'] for r in rows])),3),flush=True)
        (HERE/'run/craftax_clocks.json').write_text(json.dumps(out,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':main()
