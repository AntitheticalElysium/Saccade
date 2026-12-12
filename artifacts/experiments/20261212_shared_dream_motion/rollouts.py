"""Paired visual worlds on the exact same endogenous motion and observation-control tape."""
import sys,json
from dataclasses import dataclass
from .live import *

class Archive:
    def __init__(self,xy,types):
        # Judge only. Absolutes and terrain never enter the movement or scene generators.
        self.observations={};self.seen={};self.offset=CAM.OFF if hasattr(CAM,'OFF') else P.facts.__globals__['OFF']
        for t,(pos,cells) in enumerate(zip(xy,types)):
            for loc,value in zip(pos+self.offset,cells):
                if np.all((loc>=0)&(loc<64)):
                    k=tuple(loc.tolist());self.seen[k]=t;self.observations[k]=int(value)
    def score_at(self,pos,t):
        locations=pos+self.offset;valid=((locations>=0)&(locations<64)).all(1)
        keys=[tuple(loc.tolist()) for loc in locations]
        target=np.array([self.observations.get(k,-1) for k in keys])
        age=np.array([t-self.seen.get(k,t) for k in keys])
        mask=valid&(target>=0)&(age>8)
        for k,ok in zip(keys,valid):
            if ok:self.seen[k]=t
        return target,mask

def factual_rgb(fr):
    n=len(fr);return fr.reshape(n,9,7,9,7,3).transpose(2,3).reshape(n,81,147)[:,:63].float()/127.5-1

def entities(split):
    labels='train' if split=='monitor' else split
    with np.load(T.ROOT/T.load_cfg()['memory']['sensor']/f's0_{labels}_labels.npz') as z:
        return {k:z[k] for k in ['s_'+m+'_'+v for m in ('zombies','skeletons','cows') for v in ('p','m')]}

def mob_mask(pos,row,animals):
    n=len(pos);out=np.zeros((n,63),bool)
    for m in ['zombies','skeletons','cows']:
        pp=animals['s_'+m+'_p'][row].astype(int)-pos[:,None]
        r,c=pp[...,0]+3,pp[...,1]+4
        inside=animals['s_'+m+'_m'][row]&(r>=0)&(r<7)&(c>=0)&(c<9)
        lane,ix=np.nonzero(inside);out[lane,r[lane,ix]*9+c[lane,ix]]=True
    return out

@torch.no_grad()
def main(seed,panel,candidate,draws=2,other='none',slow=None):
    stem=f'dream_{seed}_{panel}_{candidate}_{other}'+(f'_slow_{slow}' if slow else '')
    if (OUT/f'{stem}.npz').exists():return
    torch.set_num_threads(2);worlds={(w,k):World(w,seed,k,slow) for w in ('ridge','mub_min') for k in (candidate,other)}
    wr=worlds['ridge',candidate];cfg=wr.cfg;spec=json.load(open(ORIG/'panels.json'))['panels'][panel]
    split=spec['split'];items=spec['items'][:32] if panel=='ordinary' else spec['items']
    items=sorted(items,key=lambda r:r['length'])
    eps={e.key:e for e in D.load_split(cfg)[split]};absolute,tiles,offset=P.raw_labels(split);animals=entities(split)
    H=32;data={}
    def save(k,x):
        a=x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)
        data.setdefault(k,[]).append(a)
    for left in range(0,len(items),4):
        selected=items[left:left+4];n=len(selected);games=[eps[r['key']] for r in selected]
        warm=128 if panel=='ordinary' else min(r['length'] for r in selected)-H
        c=gather(wr,games,[0]*n,warm+H,seedof(panel,left,'fix'))
        roots=np.array([offset[e.shard,e.slot] for e in games])
        origin=absolute[roots].astype(int);names=[e.key for e in games]
        known=[Archive(absolute[r:r+warm].astype(int),tiles[r:r+warm]) for r in roots]
        with T.autocast(wr.device,cfg):
            native={k:w.prefix(c,warm,seedof(panel,left,'warm')) for k,w in worlds.items()}
        trial_worlds=worlds.copy()
        if panel=='replicate' and slow is None:
            for w in ('ridge','mub_min'):
                trial_worlds[w,'cleared']=worlds[w,candidate]
                native[w,'cleared']=native[w,candidate]
        classes0={key:trial_worlds[key].reader(st.p[:,0].float(),st.v[:,0].float()) for key,st in native.items()}
        load=np.array([len(np.unique(absolute[r:r+warm-4],axis=0)) for r in roots])
        # Both writer sources supply a tape. Each follower reuses the chosen gaze,
        # sampled outcomes and displacement as well as diffusion noise at every step.
        schedules=[('sample',driver,dr) for driver in ('ridge','mub_min') for dr in range(draws)]
        schedules += [('native_sample',d,0) for d in ('ridge','mub_min')]
        schedules += [('record',d,0) for d in ('ridge','mub_min')]
        for policy,driver,dr in schedules:
            lead=(driver,other if policy=='native_sample' else candidate);order=[lead,*[k for k in trial_worlds if k!=lead]]
            state={k:v.fork() for k,v in native.items()};previous_class=classes0.copy()
            for key,st in state.items():
                if key[1]=='cleared':
                    ww=trial_worlds[key]
                    st.bank=(M.PlaceStream if key[0]=='ridge' else DREAM.CodedStream)(ww.den.place,n,ww.device)
            memory=[copy.copy(k) for k in known]
            for m in memory:m.seen=m.seen.copy()
            cumulative=torch.zeros_like(state[lead].xy)
            ever=np.ones(n,bool)
            for h in range(H):
                t=warm+h;a=c['prev_action'][:,t:t+1]
                random=seedof(panel,left,dr,h,'dream')
                actual=c['position'][:,t:t+1]-c['position'][:,t-1:t]
                if policy!='record':step=worlds[lead].sampled_step(state[lead],a,random)
                else:step=actual
                cumulative+=step
                pos=(state[lead].xy+step)[:,0].cpu().numpy()+origin
                assert np.array_equal(pos,origin+(native[lead].xy+cumulative)[:,0].cpu().numpy())
                samepos=(pos==absolute[roots+t]).all(1);ever&=samepos
                targets,masks=zip(*[mem.score_at(x,t) for mem,x in zip(memory,pos)])
                target=torch.tensor(np.stack(targets),device='cuda');mask=torch.tensor(np.stack(masks),device='cuda')
                mm=torch.tensor(mob_mask(absolute[roots+t].astype(int),roots+t,animals),device='cuda')
                factual=torch.tensor(tiles[roots+t,:63].astype(int),device='cuda')
                real=factual_rgb(c['frames'][:,t])
                signals=None
                save('episode',names);save('driver',[driver]*n);save('policy',[policy]*n);save('draw',[dr]*n);save('h',[h+1]*n);save('load',load)
                save('step',step[:,0]);save('action',a[:,0]);save('actual_step',actual[:,0]);save('pose_match',samepos);save('trajectory_match',ever.copy())
                new_mask=(target<0)&torch.as_tensor((((pos[:,None]+P.facts.__globals__['OFF'])>=0)&((pos[:,None]+P.facts.__globals__['OFF'])<64)).all(-1),device='cuda')
                changed=(target>=0)&(target!=factual)
                save('archive',mask.sum(1));save('mobs',mm.sum(1));save('new',new_mask.sum(1));save('changed',changed.sum(1));save('actual_terminal',c['terminated'][:,t])
                for key in order:
                    w=trial_worlds[key];st=state[key];prev=st.p[:,0].float()
                    new,cls,rgb,outputs,rnll=w.generate(st,c,t,step,random,fixed=signals)
                    if signals is None:signals=outputs
                    else:
                        for x,y in zip(signals,outputs):assert torch.equal(x,y)
                    assert torch.equal(st.xy,native[key].xy+cumulative)
                    ix,iy,ok=measured(prev,new,previous_class[key],cls);previous_class[key]=cls
                    pred=cls.argmax(-1);crop=(rgb-real).square().mean(-1)
                    prefix='_'.join(key)+'_'
                    for k,v in dict(camera_t=ix,camera_c=iy,conf=ok,correct_known=((pred==target)&mask).sum(1),
                                    archive_rgb=(crop*mask).sum(1),rgb=crop.mean(1),actual_correct=(pred==factual).sum(1),
                                    mob_rgb=(crop*mm).sum(1),new_rgb=(crop*new_mask).sum(1),fresh_change_correct=((pred==factual)&changed).sum(1),reward_nll=rnll).items():save(prefix+k,v)
                save('fix',signals[0][:,0]);save('ended',signals[2][:,0])
        print(stem,left+n,'/',len(items),flush=True)
    np.savez_compressed(OUT/f'{stem}.npz',**{k:np.concatenate(v) for k,v in data.items()})
if __name__=='__main__':main(int(sys.argv[1]),sys.argv[2],sys.argv[3],int(sys.argv[4]) if len(sys.argv)>4 else 2,sys.argv[5] if len(sys.argv)>5 else 'none',sys.argv[6] if len(sys.argv)>6 else None)
