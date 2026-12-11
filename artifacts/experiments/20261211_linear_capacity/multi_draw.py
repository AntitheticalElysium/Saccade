"""Repeat dream draws from exactly the same real prefix; retain episodes as the statistical unit."""
from pathlib import Path
import json
import numpy as np
import torch
from saccade import model as M,data as D,train as T
from .panel import OUT,OLD,load_world
from .route_tags import enable
from .stream import RankOneStream
from .direct import DirectStream


@torch.no_grad()
def prefix(world,cfg,c,warm,cls,seed):
    dev=torch.device('cuda');n=len(c['frames'])
    bank=cls(world.denoiser.place,n,dev);cache=world.denoiser.new_cache()
    rec=world.record.zero(n,dev);carry=world.belief.initial(n,dev)
    pred=torch.zeros(n,1,cfg['belief']['width'],device=dev);gen=torch.Generator(device=dev)
    with T.autocast(dev,cfg):
        for left in range(0,warm,32):
            s=slice(left,min(warm,left+32))
            obs=world.perception(c['frames'][:,s],c['fixation'][:,s])
            before,after=world.record.scan(world.record.input(obs.p),c['first'][:,s],rec)
            emb=world.belief.percept_embed(obs,after)
            y,carry=world.belief(world.belief.tokens(emb,*(c[k][:,s] for k in ('reward','terminated','action'))),carry)
            current=torch.cat((pred,y[:,1::2]),1);belief=world.belief.memory(current[:,:-1])
            for j in range(obs.p.shape[1]):
                t=left+j;sl=slice(t,t+1);one=slice(j,j+1);fix=obs.fix[:,one]
                bank.read(c['position'][:,sl],c['ts'][:,sl],c['episode'][:,sl],fix)
                cache=M.context_pass(world.denoiser,tuple(z[:,one] for z in obs.parts()),c['prev_action'][:,sl],
                                     (belief[:,one],before[:,one]),fix,cache,cfg,gen.manual_seed(seed+t),place=bank)
            pred=current[:,-1:];rec=after[:,-1]
    return bank,cache,rec,carry,pred


@torch.no_grad()
def trial(world,cfg,c,warm,base,seed,draw):
    bank,cache,rec,carry,pred=base
    dev=pred.device;store=bank.fork();gen=torch.Generator(device=dev)
    costs={k:[] for k in ('latent','reward','pixels')}
    with T.autocast(dev,cfg):
        for t in range(warm,warm+32):
            s=slice(t,t+1);fix=c['fixation'][:,s];obs=world.perception(c['frames'][:,s],fix)
            store.read(c['position'][:,s],c['ts'][:,s],c['episode'][:,s],fix)
            cond=(world.belief.memory(pred),rec[:,None]);prev=c['prev_action'][:,s]
            parts=M.sample(world.denoiser,[z.shape[2:] for z in obs.parts()],prev,cond,fix,cache,cfg,gen.manual_seed(seed+3512+t+draw*83479),place=store)
            cache=M.context_pass(world.denoiser,parts,prev,cond,fix,cache,cfg,gen.manual_seed(seed+t+draw*83479),place=store)
            _,after=world.record.scan(world.record.input(parts[0]),c['first'][:,s],rec)
            emb=world.belief.percept_embed(M.Percept(*parts,fix),after)
            inputs=world.belief.tokens(emb,*(c[k][:,s] for k in ('reward','terminated','action')))
            costs['reward'].append(world.outcome.reward_logp(world.outcome.features(pred,None),c['reward'][:,s])[:,0].float())
            cells=M.window(fix);real=M.cell_pixels(M.crop(c['frames'][:,s],fix)).float()/127.5-1
            mean=world.pixels(world.tsp.reconstruct(parts[1],parts[2],cells),parts[2],cells)[0]
            costs['pixels'].append((mean.float()-real).square().flatten(1).mean(1))
            pred,carry=world.belief(inputs,carry,backend='contiguous');pred=pred[:,1:2];rec=after[:,0]
            costs['latent'].append((parts[0].float()-obs.p.float()).square().flatten(1).mean(1))
    return {k:torch.stack(v,1).cpu().numpy() for k,v in costs.items()}


def main():
    torch.set_num_threads(2);cfg,world=load_world(OLD/'seed2/native/weights.pt');enable(world.denoiser.place)
    names=json.load(open(OUT/'confirmation_native.json'))['episode_keys']
    lookup={e.key:e for e in D.load_split(cfg)['dev']};eps=[lookup[key] for key in names]
    fix=D.fixation_prior(np.random.default_rng(72605),(len(eps),1024));warm=992;dev=torch.device('cuda')
    out={};anchor=json.load(open(OUT/'dream_stable-direct_confirmation.json'))
    for l in range(0,len(eps),4):
        data=D.gather(eps,[[(l+i,i+1,t,*fix[l+i,t]) for t in range(1024)] for i in range(4)],sensor=cfg['memory']['sensor'])
        c=T.tensors(data,dev);seed=74039+l*37
        for name,cls in (('ridge',RankOneStream),('packed',DirectStream)):
            base=prefix(world,cfg,c,warm,cls,seed)
            for draw in (0,2,3,4,5,6,7):
                q=trial(world,cfg,c,warm,base,seed,draw)
                if draw==0:
                    for k,v in q.items():
                        np.testing.assert_array_equal(v,np.asarray(anchor['raw'][name][k],dtype=np.float32)[l:l+4])
                else:
                    for k,v in q.items():out.setdefault(f'{draw}_{name}_{k}',[]).append(v)
            del base
        print(l+4,flush=True)
    np.savez_compressed(OUT/'dream_extra_draws.npz',episodes=np.asarray(names),**{k:np.concatenate(v) for k,v in out.items()})
if __name__=='__main__':main()
