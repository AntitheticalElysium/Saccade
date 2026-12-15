"""Causal full-world read, stable raw-pixel judgements and changed-tile cohorts."""
import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from saccade import model as M,data as D,train as T
from .train_arm import HERE,OUT,HIST,load
from .panels import facts,raw_labels
from .bank import install
from .probe import fit

MASKS=("archive","exact","shifted","new","changed","unseen_change","stable")

def model_for(mode,seed,weights_mode=None):
    cfg=T.load_cfg();world=M.M0(cfg);orig=load(HIST/'native/weights.pt')['model']
    state=orig if seed==0 else load(OUT/f"train_{weights_mode or mode}_{seed}_96_16/world.pt")
    world.load_state_dict(state)
    reference=M.Perception(cfg);reference.load_state_dict({k[len('perception.'):]:v for k,v in orig.items() if k.startswith('perception.')})
    world=world.cuda().eval().requires_grad_(False)
    if mode!='ridge':install(world.denoiser.place,mode)
    return cfg,world,reference.cuda().eval().requires_grad_(False)


def distorted(pos,key):
    step=np.diff(pos,axis=0,prepend=pos[:1])
    seed=int(hashlib.sha256(key.encode()).hexdigest()[:8],16)
    drop=np.random.default_rng(seed).random(len(step))<.10
    step[drop]=0
    return np.cumsum(step,axis=0).astype(int)


@torch.no_grad()
def evaluate(mode,seed,name,drift,weights_mode=None):
    dest=OUT/'eval';dest.mkdir(exist_ok=True)
    label=mode if weights_mode is None else f'{mode}-on-{weights_mode}'
    path=dest/f'{label}_{seed}_{name}{"_drift" if drift else ""}.npz'
    if path.exists():return
    torch.set_num_threads(2);cfg,m,reference=model_for(mode,seed,weights_mode);dev=torch.device('cuda')
    reader=fit(m,cfg,"initial" if seed==0 else f"{weights_mode or mode}_{seed}")
    plan=json.load(open(OUT/'panels.json'))['panels'][name];items=sorted(plan['items'],key=lambda x:x['length'])
    split=plan['split'];eps=D.load_split(cfg)[split];by={e.key:e for e in eps}
    p,v,offset=raw_labels(split);den=m.denoiser;mem=den.place
    outs=[];ground=[];original_memory=m.belief.memory
    for start in range(0,len(items),4):
        batch=items[start:start+4];n=len(batch);games=[by[item['key']] for item in batch]
        lens=np.asarray([item['length'] for item in batch]);largest=int(lens.max())
        data=[];fix=[];poses=[]
        for e,length in zip(games,lens):
            off=offset[e.shard,e.slot];pos=p[off:off+length].astype(int)
            data.append(facts(pos,v[off:off+length]))
            fix.append(D.fixation_prior(np.random.default_rng(int(hashlib.sha256((e.key+'look').encode()).hexdigest()[:8],16)),(length,)))
            poses.append(distorted(pos,e.key) if drift else pos-pos[0])
        state=mem.empty(n,8,dev);carry=m.belief.initial(n,dev);record=m.record.zero(n,dev);cache=torch.zeros(n,9,256,device=dev)
        for left in range(0,largest,64):
            ix=np.arange(left-8,left+64)
            src=[[None if t<0 or t>=lens[i] else (i,i+1,int(t),*fix[i][t]) for t in ix] for i in range(n)]
            chunk=D.gather(games,src,sensor=cfg['memory']['sensor'])
            if drift:
                for i in range(n):
                    valid=(ix>=0)&(ix<lens[i]);chunk['position'][i,valid]=poses[i][ix[valid]]
            samples=[]
            for i,L in enumerate(lens):
                if left>=L or left<64:continue
                for j in range(64):
                    t=j+left
                    # Broad sample for ordinary; last 256 for the late load panel.
                    normal=t%16==7 and (name in ('ordinary','changes') or t>=L-256)
                    changed=(name=='changes' and bool(data[i]['changed'][t].any()))
                    if normal or changed:samples.append((i,j+8,normal))
            if not samples and left+64>=largest:break
            def save_b(belief):
                saved_b.append(belief)
                return original_memory(belief)
            def score(den,parts,pa,bm,xy,uid,valid,*unused,place=None,**unused_kw):
                M.place_context(den,parts,pa,bm,xy,uid,valid,place,cfg,torch.Generator(device=dev).manual_seed(698700+start*31+left))
                if not samples:return torch.zeros_like(valid,dtype=torch.float32)
                priors={}
                with torch.autocast('cuda',enabled=False):
                    phases=mem.location.phase(place.pos)
                    for s,store in enumerate(mem.stores):
                        priors[s]=mem.tokens((mem.feature(s,phases)@store.W2_0.T)*valid[...,None],xy)
                # Same images and fixation tape encode the reference for every checkpoint.
                raw=torch.as_tensor(chunk['frames'],device=dev)
                for off in range(0,len(samples),16):
                    sub=samples[off:off+16]; ii,jj,std=(np.array(x) for x in zip(*sub))
                    i=torch.as_tensor(ii,device=dev);j=torch.as_tensor(jj,device=dev)
                    ts=left+jj-8
                    w=j[:,None]+torch.arange(-8,1,device=dev)
                    get=lambda z:z[i[:,None],w]
                    true=tuple(get(z) for z in parts)
                    actual_frame=raw[i,j]
                    refp,refv=reference.periphery(actual_frame)
                    truth_pixels=actual_frame.view(-1,9,7,9,7,3).transpose(2,3).reshape(-1,81,147).float()/127.5-1
                    cell=torch.arange(81,device=dev).expand(len(i),-1)
                    masks={k:np.stack([data[a][k][t] for a,t in zip(ii,ts)]) for k in MASKS}
                    fields=dict(episode=np.array([start+a for a in ii]),time=ts,regular=std.astype(bool),
                                load=np.array([len(np.unique(poses[a][:max(0,t-4)],axis=0)) for a,t in zip(ii,ts)]))
                    for k,mask in masks.items():fields['n_'+k]=mask.sum(1)
                    kinds=torch.as_tensor(np.stack([data[a]['kind'][t] for a,t in zip(ii,ts)]),device=dev)
                    stale=torch.as_tensor(np.stack([data[a]['old_kind'][t] for a,t in zip(ii,ts)]),device=dev)
                    # The judge reads the current checkpoint's own representation.
                    def terrain(p,v,key):
                        with torch.autocast('cuda',enabled=False):
                            logits=reader(p,v);best=logits.argmax(-1)
                            latest=logits.gather(-1,kinds[...,None])[...,0];obsolete=logits.gather(-1,stale[...,None])[...,0]
                            correct=(best==kinds).cpu().numpy()
                            prefers=(latest>obsolete).cpu().numpy()
                        for cat,mask in masks.items():fields[key+'correct_'+cat]=(correct*mask).sum(1)
                        fields[key+'prefers_latest']=(prefers*masks['changed']).sum(1)
                    terrain(true[0][:,-1],true[2][:,-1],"real_")
                    gen=torch.Generator(device=dev).manual_seed(921590+start*839+left*129+off)
                    curr=tuple(get(z) for z in bm);aux=get(pa),curr,get(xy),get(uid),get(valid)
                    for lv in (0,4):
                        sig=torch.full((len(i),9),cfg['edm']['shortcut']['context_signal'],device=dev,dtype=torch.long);sig[:,-1]=lv
                        tau=sig.float()/den.k_max;code=M.shortcut_code(sig,torch.full_like(sig,den.k_max.bit_length()-1),den.k_max)
                        noisy=tuple(z.float()*M._bcast(tau,z)+torch.randn(z.shape,device=dev,generator=gen)*(1-M._bcast(tau,z)) for z in true)
                        for arm,reads in (('intact',place.reads),('empty',priors)):
                            rd=M.PlaceReads(mem,{s:get(z) for s,z in reads.items()})
                            pred=[z[:,-1] for z in den(noisy,(code,code),*aux,rd)]
                            own=(pred[0].float()-true[0][:,-1].float()).square().sum(-1)
                            shared=(pred[0].float()-refp.float()).square().sum(-1)
                            decoded=m.pixels(m.tsp.predict(saved_b[0][i,j],pred[0],pred[2],cell),pred[2],cell)[0]
                            mse=(decoded.float()-truth_pixels).square().mean(-1)
                            key=arm+str(lv)+'_'
                            terrain(pred[0],pred[2],key)
                            fields[key+'map']=shared[:,:63].sum(1).cpu().numpy()
                            fields[key+'hud']=shared[:,63:].sum(1).cpu().numpy()
                            fields[key+'light']=(pred[2].float()-refv.float()).square().sum(-1).cpu().numpy()
                            for lab,err in [('ref',shared),('own',own),('rgb',mse)]:
                                per=err[:,:63].cpu().numpy()
                                fields[key+lab+'_all']=per.sum(1)
                                for k,mask in masks.items():fields[key+lab+'_'+k]=(per*mask).sum(1)
                    outs.append(fields)
                return torch.zeros_like(valid,dtype=torch.float32)
            saved_b=[]
            with patch.object(M,'shortcut_loss',score),patch.object(m.belief,'memory',save_b):
                terms,carry,cache,record,state=T.p1_losses(m,chunk,carry,cache,None,cfg,np.zeros(n,bool),1,record=record,place=state)
            if samples and all(lens>left+63):
                ground.append(dict(group=start,chunk=left,**{k:float(terms[k]) for k in ('tsp','rec','reward_forecast_1','cont_forecast')}))
        print(mode,seed,name,drift,start+n,flush=True)
    arrays={k:np.concatenate([z[k] for z in outs]) for k in outs[0]}
    np.savez_compressed(path,**arrays)
    path.with_suffix('.json').write_text(json.dumps(dict(episodes=[i['key'] for i in items],grounded=ground),indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode');p.add_argument('seed',type=int);p.add_argument('name');p.add_argument('--drift',action='store_true');p.add_argument('--weights-mode')
    evaluate(**vars(p.parse_args()))
