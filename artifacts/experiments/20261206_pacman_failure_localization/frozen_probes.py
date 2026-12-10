"""Localize restart timing, named-ghost prediction, and first-step movement in frozen v2."""
import importlib
import json
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from saccade import data as D, model as M
from artifacts.pacman_display.readers import StateReader
from artifacts.pacman_display.world import load_world

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
F = importlib.import_module('artifacts.experiments.20261206_demo_failure_audit.frozen')
SHORT = importlib.import_module('artifacts.experiments.20261206_v3_result_audit.short_prefix')
CPU = torch.device('cpu')


def move(a,b):
    out = np.asarray(a-b,dtype=float)
    out[...,0] = (out[...,0]+112)%224-112
    return out


def restart_pairs(episodes):
    rng = np.random.default_rng(29011)
    outcome = []
    for i in rng.permutation(len(episodes)):
        s = D.episode_fields(episodes[i])['game_state'].numpy()
        hit = [int(t) for t in np.flatnonzero((s[:-1]==2)&(s[1:]==1))+1 if t>=112 and (s[t-24:t]==2).all()]
        if hit: outcome.append((int(i),int(rng.choice(hit))))
        if len(outcome)>=32: break
    return outcome


def clock_auc(before, after):
    """Episode-paired ranking on groups excluded from fit, with fixed regularization."""
    before, after = (np.stack(x).reshape(len(x),-1) for x in (before,after))
    diff = after-before
    scores = np.zeros(len(diff),dtype=bool)
    folds=np.array_split(np.random.default_rng(29012).permutation(len(diff)),5)
    for test in folds:
        fit=np.setdiff1d(np.arange(len(diff)),test)
        scale=np.maximum(np.sqrt(np.mean(diff[fit]**2,axis=0)),1e-4)
        train=diff[fit]/scale/np.sqrt(diff.shape[1])
        weight=train.T @ np.linalg.solve(train@train.T+.1*np.eye(len(fit)), np.ones(len(fit)))
        scores[test]=(diff[test]/scale @ weight)>0
    return int(scores.sum())


@torch.inference_mode()
def samples(model,cfg,warms,actions,seed,k=4):
    cache,_,belief,raw,_,shapes=F.FIRST.P.stack_snaps(warms)
    view=dict(cfg,edm=dict(cfg['edm'],sampler=dict(cfg['edm']['sampler'],steps=k)))
    pa=torch.as_tensor(actions,dtype=torch.long)[:,None]
    look=torch.full((len(warms),1,2),4,dtype=torch.long)
    return M.sample(model.denoiser,shapes,pa,(model.belief.memory(belief),raw[:,None]),look,cache,view,
                    torch.Generator().manual_seed(seed))[0][:,0]


@torch.inference_mode()
def phase_probability(reader,p):
    return reader.heads.status(p.flatten(1))[:,:6].softmax(-1)[:,1].numpy()


@torch.inference_mode()
def clock(model,cfg,episodes,reader):
    pairs=restart_pairs(episodes)
    assert len(pairs)==32
    conditions=('early','late','early_belief','early_record','early_cache','late_belief','late_record','late_cache')
    probability={k:[] for k in conditions}
    different, exact, fact_late, fact_early = [], [], [], []
    features={k:[[],[]] for k in ('previous_periphery','belief','record','cache_tail')}
    for j in range(0,len(pairs),8):
        batch=pairs[j:j+8]
        e=[SHORT.warm_short(model,cfg,episodes,i,t-8,96) for i,t in batch]
        l=[SHORT.warm_short(model,cfg,episodes,i,t,96) for i,t in batch]
        raw_e=np.stack([D.frames_of(episodes[i],t-9,t-9)[0] for i,t in batch])
        raw_l=np.stack([D.frames_of(episodes[i],t-1,t-1)[0] for i,t in batch])
        different.extend((raw_e!=raw_l).mean((1,2,3)).tolist())
        for i,t in batch:
            # Compare the complete denoiser context, before adding independent context noise.
            old=D.frames_of(episodes[i],t-24,t-9)
            new=D.frames_of(episodes[i],t-16,t-1)
            exact.append(bool(np.array_equal(old,new)))
        for row,p in enumerate((raw_e,raw_l)):
            feat=model.perception.periphery(torch.from_numpy(p))[0]
            features['previous_periphery'][row].extend(feat.numpy())
        for row,p in enumerate((e,l)):
            features['belief'][row].extend(v[2][0].float().numpy() for v in p)
            features['record'][row].extend(v[3][0].float().numpy() for v in p)
            # Same tensor shape and cache length for the paired histories.
            features['cache_tail'][row].extend(v[0]['kv'][-1][1][0].float().numpy() for v in p)
        for lag,check in ((8,fact_early),(0,fact_late)):
            target=np.stack([D.frames_of(episodes[i],t-lag,t-lag)[0] for i,t in batch])
            latent=model.perception.periphery(torch.from_numpy(target))[0]
            status=reader.heads.status(latent.flatten(1))[:,:6]
            check.extend((status.argmax(1)==1).tolist())
        actions=[int(D.episode_fields(episodes[i])['actions_taken'][t-1]) for i,t in batch]
        by_key={'early':e,'late':l}
        for name,idx in (('belief',2),('record',3),('cache',0)):
            def swap(src,dst):return [tuple(b[q] if q==idx else a[q] for q in range(len(a))) for a,b in zip(src,dst)]
            by_key[f'early_{name}']=swap(e,l)
            by_key[f'late_{name}']=swap(l,e)
        for name,warm in by_key.items():
            values=[phase_probability(reader,samples(model,cfg,warm,actions,29022+j+100*d)) for d in range(2)]
            probability[name].extend(np.stack(values,1).tolist())
    report=dict(roots=pairs, exact_16_frame_matches=sum(exact),last_frame_difference_median=float(np.median(different)),
                last_frames_equal=sum(x==0 for x in different),ready_factual=[sum(fact_early),sum(fact_late)],
                crossfit_late_ranking={k:clock_auc(*v) for k,v in features.items()},
                probabilities=probability)
    return report


@torch.inference_mode()
def ghost(model,cfg,episodes,reader):
    roots=json.loads((EXP/'20261206_demo_failure_audit/run/frozen_v2.json').read_text())['open_starts'][:24]
    names=('real','previous_real','k1','k4','k8','half_signal')
    observed={k:[] for k in names}
    for j in range(0,len(roots),8):
        rows=roots[j:j+8]
        warm=[SHORT.warm_short(model,cfg,episodes,i,t,96) for i,t in rows]
        action=[int(D.episode_fields(episodes[i])['actions_taken'][t-1]) for i,t in rows]
        target=np.stack([D.frames_of(episodes[i],t,t)[0] for i,t in rows])
        obs=model.perception(torch.from_numpy(target[:,None]),torch.full((len(rows),1,2),4,dtype=torch.long))
        observed['real'].append(F.readings(reader,obs.p)['ghosts'][:,0])
        previous=np.stack([D.frames_of(episodes[i],t-1,t-1)[0] for i,t in rows])
        p_prev,_=model.perception.periphery(torch.from_numpy(previous))
        observed['previous_real'].append(F.readings(reader,p_prev[:,None])['ghosts'][:,0])
        for k in (1,4,8):
            x=samples(model,cfg,warm,action,29111+j,k)
            observed[f'k{k}'].append(F.readings(reader,x[:,None])['ghosts'][:,0])
        cache,_,belief,record,_,_=F.FIRST.P.stack_snaps(warm)
        partial=M.context_noise(obs.parts(),.5,torch.Generator().manual_seed(29111+j))
        k=model.denoiser.k_max
        code=torch.full((len(rows),1),M.shortcut_code(k//2,k.bit_length()-1,k),dtype=torch.long)
        z,_=model.denoiser.step(partial,code,torch.tensor(action)[:,None],(model.belief.memory(belief),record[:,None]),obs.fix,cache)
        observed['half_signal'].append(F.readings(reader,z[0])['ghosts'][:,0])
    found={k:np.concatenate(v) for k,v in observed.items()}
    actual=found['real']
    valid=np.isfinite(actual).all(-1)
    persistent=valid & np.isfinite(found['previous_real']).all(-1)
    stats={}
    for k,x in found.items():
        read=np.isfinite(x).all(-1)
        good=(np.linalg.norm(move(x,actual),axis=-1)<=8)&valid
        stats[k]=dict(ghosts=int(valid.sum()),not_visible=int((~read&valid).sum()),within8=int(good.sum()),
                      persistent_ghosts=int(persistent.sum()),persistent_misses=int((~read&persistent).sum()),
                      persistent_within8=int((good&persistent).sum()))
    return dict(roots=roots,scores=stats)


@torch.inference_mode()
def motion(model,cfg,episodes,reader):
    p=EXP/'20261204_pacman_corpus_v2/run/positions_v2.npz'
    rows=[]
    rng=np.random.default_rng(29289)
    with np.load(p) as f:
        offsets=np.r_[0,np.cumsum(f['lengths'])]
        index={str(k):(offsets[j],offsets[j+1]) for j,k in enumerate(f['keys'])}
        xy=f['pos']
        for i in rng.permutation(len(episodes)):
            e=episodes[i]
            if e.key not in index:continue
            a,b=index[e.key]
            truth=xy[a:b]
            actions=D.episode_fields(e)['actions_taken'].numpy()
            if len(truth)!=e.T+1:continue
            phase=D.episode_fields(e)['game_state'].numpy()
            od=move(truth[1:],truth[:-1])
            heading=np.array([[0,0],[0,-1],[-1,0],[0,1],[1,0]])[actions]
            speed=(od*heading).sum(-1)
            side=np.abs(od[:,0]*heading[:,1]-od[:,1]*heading[:,0])
            legal=(speed>=3)&(speed<=8)&(side<1)&(phase[1:]==0)&(phase[:-1]==0)
            idx=np.flatnonzero(legal[:-4]&legal[1:-3]&legal[2:-2]&legal[3:-1]&legal[4:]&
                              (actions[:-4]==actions[4:])&(actions[1:-3]==actions[3:-1])&(actions[1:-3]==actions[2:-2])&
                              (actions[1:-3]==actions[:-4]))+3
            idx=idx[idx>=110]
            if len(idx):
                t=int(rng.choice(idx)); rows.append((int(i),t,int(actions[t-1]),truth[t-1],truth[t]))
            if len(rows)>=32:break
    assert len(rows)==32
    result={k:[] for k in ('factual','sampled')}
    for j in range(0,len(rows),8):
        block=rows[j:j+8]
        w=[SHORT.warm_short(model,cfg,episodes,i,t,96) for i,t,*_ in block]
        frames=np.stack([D.frames_of(episodes[i],t,t)[0] for i,t,*_ in block])
        p_real=model.perception.periphery(torch.tensor(frames))[0]
        p_sample=samples(model,cfg,w,[v[2] for v in block],29292+j)
        for key,values in (('factual',p_real),('sampled',p_sample)):
            result[key].append(reader.player.read(values.float())[0].numpy())
    origin,target=(np.stack([x[i] for x in rows]) for i in (3,4))
    ref=move(target,origin)
    report={}
    for k,v in result.items():
        d=move(np.concatenate(v),origin)
        good=np.isfinite(d).all(1)
        a=(d*ref).sum(1)/(ref**2).sum(1)
        report[k]={'readable':int(good.sum()),'median_signed_progress':float(np.median(a[good])),
                   'mean_signed_progress_missing_as_zero':float(np.nan_to_num(a).mean()),
                   'below_half_progress_or_unreadable':int((~good|(a<.5)).sum()),
                   'signed_progress':[float(v) if ok else None for v,ok in zip(a,good)]}
    return dict(roots=[list(x[:3]) for x in rows],scores=report)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--only',nargs='+',choices=('clock','ghost','motion'))
    args=ap.parse_args()
    torch.set_num_threads(3)
    reader=StateReader(F.READER)
    model,cfg=load_world(F.V2,CPU,reader.world_sha256)
    episodes=D.load_split(cfg)['dev']
    t0=perf_counter()
    out=HERE/'run/frozen_probes.json'
    report=json.loads(out.read_text()) if args.only and out.exists() else {}
    for test in (clock,ghost,motion):
        name=test.__name__
        if args.only and name not in args.only:continue
        report[name]=test(model,cfg,episodes,reader)
        out.write_text(json.dumps(report,indent=2)+'\n')
        print(name,round(perf_counter()-t0),flush=True)


if __name__=='__main__': main()
