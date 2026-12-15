"""Own generated percepts and recurrent states after matched recorded histories."""
import argparse
import time
import json
import numpy as np
import torch
from saccade import data as D,model as M,train as T
from .panel import OUT,OLD,CK,load_world
from .stream import RankOneStream
from .packed_stream import PackedStream
from .direct import DirectStream


@torch.no_grad()
def branch(world,cfg,c,warm,cls,seed,draw=0):
    dev=torch.device('cuda');den=world.denoiser.place
    n=len(c['frames']);bank=cls(den,n,dev);cache=world.denoiser.new_cache()
    rec=world.record.zero(n,dev);carry=world.belief.initial(n,dev)
    pred=torch.zeros(n,1,cfg['belief']['width'],device=dev)
    gen=torch.Generator(device=dev);bad=[];reward=[];pixels=[];times=[]
    with T.autocast(dev,cfg):
        torch.cuda.synchronize();start=time.perf_counter()
        for left in range(0,warm,32):
            s=slice(left,min(warm,left+32))
            obs=world.perception(c['frames'][:,s],c['fixation'][:,s])
            before,after=world.record.scan(world.record.input(obs.p),c['first'][:,s],rec)
            emb=world.belief.percept_embed(obs,after)
            inputs=world.belief.tokens(emb,*(c[k][:,s] for k in ('reward','terminated','action')))
            y,carry=world.belief(inputs,carry)
            current=torch.cat((pred,y[:,1::2]),1);belief=world.belief.memory(current[:,:-1])
            for j in range(obs.p.shape[1]):
                t=left+j;sl=slice(t,t+1);one=slice(j,j+1);fix=obs.fix[:,one]
                bank.read(c['position'][:,sl],c['ts'][:,sl],c['episode'][:,sl],fix)
                cache=M.context_pass(world.denoiser,tuple(z[:,one] for z in obs.parts()),c['prev_action'][:,sl],
                                     (belief[:,one],before[:,one]),fix,cache,cfg,gen.manual_seed(seed+t),place=bank)
            pred=current[:,-1:];rec=after[:,-1]
        torch.cuda.synchronize();pref=time.perf_counter()
        fork=bank.fork()
        for t in range(warm,warm+32):
            s=slice(t,t+1);fix=c['fixation'][:,s];obs=world.perception(c['frames'][:,s],fix)
            fork.read(c['position'][:,s],c['ts'][:,s],c['episode'][:,s],fix)
            context=(world.belief.memory(pred),rec[:,None])
            parts=M.sample(world.denoiser,[z.shape[2:] for z in obs.parts()],c['prev_action'][:,s],context,fix,cache,cfg,gen.manual_seed(seed+3512+t+draw*83479),place=fork)
            cache=M.context_pass(world.denoiser,parts,c['prev_action'][:,s],context,fix,cache,cfg,gen.manual_seed(seed+t+draw*83479),place=fork)
            _,after=world.record.scan(world.record.input(parts[0]),c['first'][:,s],rec)
            crop=M.Percept(*parts,fix);tok=world.belief.percept_embed(crop,after)
            inputs=world.belief.tokens(tok,*(c[k][:,s] for k in ('reward','terminated','action')))
            reward.append(world.outcome.reward_logp(world.outcome.features(pred,None),c['reward'][:,s])[:,0].float())
            f,cells=parts[1],M.window(fix)
            real=M.cell_pixels(M.crop(c['frames'][:,s],fix)).float()/127.5-1
            pred_mean=world.pixels(world.tsp.reconstruct(f,parts[2],cells),parts[2],cells)[0]
            pixels.append((pred_mean.float()-real).square().flatten(1).mean(1))
            pred,carry=world.belief(inputs,carry,backend='contiguous');pred=pred[:,1:2];rec=after[:,0]
            bad.append((parts[0].float()-obs.p.float()).square().flatten(1).mean(1))
        torch.cuda.synchronize();end=time.perf_counter()
    return dict(latent=torch.stack(bad,1).cpu().numpy(),reward=torch.stack(reward,1).cpu().numpy(),pixels=torch.stack(pixels,1).cpu().numpy()),[(pref-start)/warm,(end-pref)/32]


def main(long,direct=False,stable=False,draw=0):
    torch.set_num_threads(2);cfg,world=load_world(OLD/'seed2/native/weights.pt' if long else CK)
    eps=D.load_split(cfg)['dev'];lookup={e.key:e for e in eps};panel='confirmation' if long else 'ordinary'
    if stable:
        from .route_tags import enable
        enable(world.denoiser.place)
    eps=[lookup[key] for key in json.load(open(OUT/f'{panel}_native.json'))['episode_keys']][:12 if long else 24]
    warm=992 if long else 64
    fix=D.fixation_prior(np.random.default_rng(72605),(len(eps),1024)) if long else np.load(OLD/'initial/acquired100_looks.npy')
    arms={'packed':DirectStream if direct else PackedStream,'ridge':RankOneStream}
    allrows={k:[] for k in arms};times={k:[] for k in arms}
    for left in range(0,len(eps),4):
        c=T.tensors(D.gather(eps,[[(left+i,i+1,t,*fix[left+i,t]) for t in range(warm+32)] for i in range(4)],sensor=cfg['memory']['sensor']),torch.device('cuda'))
        for name,cls in list(arms.items())[::1 if left//4%2==0 else -1]:
            ans,dt=branch(world,cfg,c,warm,cls,74039+left*37,draw)
            allrows[name].append(ans);times[name].append(dt)
        print(panel,left+4,flush=True)
    a,b=[{k:np.concatenate([part[k] for part in allrows[name]]) for k in allrows[name][0]} for name in ('ridge','packed')]
    ix=np.random.default_rng(63095).integers(len(eps),size=(5000,len(eps)));stats={}
    for k in a:
        stats[k]={}
        for i,j in ((0,1),(0,8),(8,16),(16,32),(0,32)):
            u=a[k][:,i:j].mean(1);v=b[k][:,i:j].mean(1)
            metric=(lambda x,y:y-x) if k=='reward' else (lambda x,y:100*(y/x-1))
            z=metric(u[ix].mean(1),v[ix].mean(1))
            stats[k][f'{i+1}-{j}']=[float(metric(u.mean(),v.mean())),*np.quantile(z,[.025,.975]).tolist()]
    mode=("stable-" if stable else "")+("direct" if direct else "packed")
    suffix=f'_draw{draw}' if draw else ''
    (OUT/f'dream_{mode}_{panel}{suffix}.json').write_text(json.dumps(dict(draw=draw,results=stats,times=times,episodes=[e.key for e in eps],raw={k:{m:np.concatenate([row[m] for row in rows]).tolist() for m in rows[0]} for k,rows in allrows.items()}),indent=2)+'\n')
    print(stats)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--long',action='store_true');a.add_argument('--direct',action='store_true');a.add_argument('--stable',action='store_true');a.add_argument('--draw',type=int,default=0);main(**vars(a.parse_args()))
