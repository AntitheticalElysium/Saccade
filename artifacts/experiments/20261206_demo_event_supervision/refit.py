"""Frozen v2 demo event supervision screen with actual held-out sampler replay."""
import importlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from saccade import data as D, model as M
from artifacts.pacman_display.readers import StateReader
from artifacts.pacman_display.world import load_world

HERE=Path(__file__).resolve().parent
F=importlib.import_module('artifacts.experiments.20261206_demo_failure_audit.frozen')
LOC=importlib.import_module('artifacts.experiments.20261206_pacman_failure_localization.frozen_probes')
ARMS=('native','whole_window','positive_focus','both_focus')
COUNT=24


def train_sites(episodes):
    rng=np.random.default_rng(40287)
    sites={k:[] for k in ('ready','terminal','quiet')}
    for i in rng.permutation(len(episodes)):
        s=D.episode_fields(episodes[i])['game_state'].numpy()
        for kind,phase,offset in (('ready',1,8),('terminal',4,4)):
            if len(sites[kind])>=COUNT:continue
            targets=np.flatnonzero((s[:-1]==2)&(s[1:]==phase))+1
            targets=[int(t) for t in targets if t>=110 and (s[t-offset:t]==2).all()]
            if targets:sites[kind].append((int(i),int(rng.choice(targets))))
        if len(sites['quiet'])<COUNT:
            running=np.flatnonzero(np.convolve(s==0,np.ones(16,dtype=int),mode='valid')==16)+8
            running=running[(running>=110)&(running<len(s))]
            if len(running):sites['quiet'].append((int(i),int(rng.choice(running))))
        if all(len(x)==COUNT for x in sites.values()):break
    assert all(len(x)==COUNT for x in sites.values()),{k:len(v) for k,v in sites.items()}
    return sites


def read_dev():
    path=LOC.HERE/'run'
    ready=json.loads((path/'frozen_probes.json').read_text())['clock']['roots'][:COUNT]
    end=json.loads((path/'events_visible.json').read_text())['terminal']['roots'][:COUNT]
    return {'ready':ready, 'terminal':end}


@torch.inference_mode()
def prepare(model,cfg,episodes,sites,offsets=None):
    groups=[]
    for name,rows in sites.items():
        offset=(offsets or {'ready':8,'terminal':4,'quiet':0})[name]
        for j in range(0,len(rows),8):
            group=rows[j:j+8];n=len(group)
            order=[(i,t-offset) for i,t in group]+([(i,t) for i,t in group] if offset else [])
            warm=[LOC.SHORT.warm_short(model,cfg,episodes,i,t,96) for i,t in order]
            commands=[int(D.episode_fields(episodes[i])['actions_taken'][t-1]) for i,t in order]
            real=np.stack([D.frames_of(episodes[i],t,t)[0] for i,t in order])
            truth=model.perception.periphery(torch.from_numpy(real))[0]
            groups.append((name,n,warm,commands,truth,40288+j,order))
    return groups


@torch.inference_mode()
def sample(model,cfg,warm,commands,n,seed,update=None,features=False):
    cache,_,belief,raw,_,shapes=F.FIRST.P.stack_snaps(warm)
    den=model.denoiser
    gen=torch.Generator().manual_seed(seed)
    batch=len(warm)
    def noise(d):
        z=torch.randn((n,1,*d),generator=gen)
        return torch.cat((z,z),0) if batch==2*n else z
    p,v=noise(shapes[0]),noise(shapes[2])
    g=torch.zeros(batch,1,*shapes[1])
    mem=model.belief.memory(belief),raw[:,None]
    acts=torch.tensor(commands)[:,None]
    look=torch.ones(batch,1,2,dtype=torch.long)
    collected=[]
    def tap(_layer,inputs):collected.append(inputs[0][:,0].clone())
    def change(_layer,inputs,out):return out+inputs[0]@update[:-1]+update[-1]
    hook=den.out[0].register_forward_pre_hook(tap) if features else None
    write=den.out[0].register_forward_hook(change) if update is not None else None
    try:
        ladder,k,delta=M.shortcut_ladder(cfg)
        cap=cfg['perception']['periphery']['tanh_clamp']
        for signal,tau in ladder:
            code=torch.full_like(acts,M.shortcut_code(signal,k,den.k_max))
            out,_=den.step((p,g,v),code,acts,mem,look,cache)
            p=p+(out[0].float().clamp(-cap,cap)-p)/(1-tau)*delta
            v=v+(out[2].float().clamp(-cap,cap)-v)/(1-tau)*delta
    finally:
        if hook is not None:hook.remove()
        if write is not None:write.remove()
    return p[:,0],torch.stack(collected,1) if features else None


def weights(name,n,truth,arm):
    out=np.ones((len(truth),81),dtype=np.float64)
    if name=='quiet' or arm=='whole_window':return out
    change=(truth[n:]-truth[:n]).norm(dim=-1).numpy()
    support=change>=.25*change.max(-1,keepdims=True)
    focus=support/(support.mean(1,keepdims=True).clip(1/81))
    out[n:]=.5+.5*focus
    if arm=='both_focus':out[:n]=.5+.5*focus
    return out


def fit(model,cfg,prepared):
    bank=[]
    layer=model.denoiser.out[0]
    width=layer.weight.shape[1]+1
    for name,n,warm,actions,y,seed,_ in prepared:
        _,h=sample(model,cfg,warm,actions,n,seed,features=True)
        err=(y[:,None]-layer(h)).detach().numpy().astype(np.float64)
        x=h.numpy().astype(np.float64)
        x=np.concatenate((x,np.ones_like(x[...,:1])),axis=-1)
        bank.append((name,n,y,x,err))
    updates={'native':None}
    for arm in ARMS[1:]:
        gram=np.zeros((width,width)); rhs=np.zeros((width,layer.weight.shape[0]))
        for name,n,y,x,target in bank:
            a=x.reshape(-1,width); resid=target.reshape(len(a),-1)
            w=np.repeat(weights(name,n,y,arm)[:,None],x.shape[1],axis=1).reshape(-1,1)
            gram+=a.T@(w*a); rhs+=a.T@(w*resid)
        ridge=.02*np.trace(gram)/width
        updates[arm]=torch.from_numpy(np.linalg.solve(gram+ridge*np.eye(width),rhs)).float()
    return updates


@torch.inference_mode()
def evaluate(model,cfg,reader,prepared,updates):
    out={k:{} for k in [*updates,'real_reader']}
    for name,n,warm,actions,y,seed,sites in prepared:
        target={'ready':1,'terminal':4}[name]
        if name not in out['native']:
            for arm in out: out[arm][name]={'event':[],'early':[],'event_prob':[], 'early_prob':[]}
        for arm in out:
            z=y if arm=='real_reader' else sample(model,cfg,warm,actions,n,seed+100,updates[arm])[0]
            logits=reader.heads.status(z.flatten(1))[:,:6]
            p=logits.softmax(-1)[:,target].tolist()
            detected=(logits.argmax(-1)==target).tolist()
            for attr,v in (("",detected),('_prob',p)):
                out[arm][name]['event'+attr].extend(v[n:]);out[arm][name]['early'+attr].extend(v[:n])
    return out


@torch.inference_mode()
def steering(model,cfg,reader,episodes,updates):
    score=F.FIRST.SCORE
    panel=json.loads(F.FIRST.PANEL.read_text())
    rows=[panel['trials'][i] for i in np.random.default_rng(40277).permutation(len(panel['trials']))[:COUNT]]
    flat={k:[] for k in updates}
    for j in range(0,len(rows),8):
        q=rows[j:j+8];n=len(q)
        warm=[LOC.SHORT.warm_short(model,cfg,episodes,r['source_index'],r['frame'],48) for r in q]*2
        commands=[r['branches'][key]['keys'][0] for key in ('turn','straight') for r in q]
        anchor,actual=score.starts_and_targets({'trials':q},('turn','straight'))
        true=np.stack([score.delta(actual[k][:,0,:2],anchor) for k in ('turn','straight')])
        for arm,w in updates.items():
            p=sample(model,cfg,warm,commands,n,40275+j,w)[0]
            xy=reader.player.read(p.float())[0].numpy().reshape(2,n,2)
            motion=score.delta(xy,anchor)
            good=(np.isfinite(motion).all(-1))&(score.norm(motion)>=1.5)&(score.aim(motion,true)>=.85)
            flat[arm].extend(good.all(0).tolist())
    return flat


def main():
    torch.set_num_threads(2)
    reader=StateReader(F.READER)
    model,cfg=load_world(F.V2,torch.device('cpu'),reader.world_sha256)
    split=D.load_split(cfg)
    t0=perf_counter()
    sites=train_sites(split['train'])
    train=prepare(model,cfg,split['train'],sites)
    _,n,warm,commands,_,seed,_=next(row for row in train if row[0]=='quiet')
    cache,_,belief,raw,_,shape=F.FIRST.P.stack_snaps(warm)
    native=M.sample(model.denoiser,shape,torch.tensor(commands)[:,None],(model.belief.memory(belief),raw[:,None]),
                    torch.ones(n,1,2,dtype=torch.long),cache,cfg,torch.Generator().manual_seed(seed))[0][:,0]
    torch.testing.assert_close(sample(model,cfg,warm,commands,n,seed)[0],native,rtol=0,atol=0)
    updates=fit(model,cfg,train)
    print('fitted',round(perf_counter()-t0),flush=True)
    dev=read_dev(); held=prepare(model,cfg,split['dev'],dev)
    result=dict(train_sites=sites,dev_sites=dev,events=evaluate(model,cfg,reader,held,updates))
    result['steering']=steering(model,cfg,reader,split['dev'],updates)
    (HERE/'run/refit.json').write_text(json.dumps(result,indent=2)+'\n')
    for arm,row in result['events'].items():
        print(arm,{k:(sum(v['event']),sum(v['early'])) for k,v in row.items()},sum(result['steering'].get(arm,[])),flush=True)


if __name__=='__main__':main()
