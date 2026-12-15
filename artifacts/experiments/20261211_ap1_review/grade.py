"""Review 7acef7bf's real qualification code on fixed monitor roots and acquired crops."""
import argparse
import inspect
import json
import tempfile
import time
from importlib import import_module
from pathlib import Path

import numpy as np
import torch
from saccade import data as D, model as M, train as T, gaze_credit as GC, predictive_eye as PE

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "20261208_ap1_handoff_speed/run/trained_memory/native"
LEGACY = import_module("artifacts.experiments.20261210_ap1_canonical.qualify_check")


def with_archive(d, cfg, model, choice, y, beliefs, p, v, rs, ri, noise, original, carry, probe, t, seed):
    """Causal window-local writes for each arm, using only its own acquired history."""
    den = model.denoiser
    mem = den.place
    assert mem is not None
    n,L = d["action"].shape
    warm = L - choice.shape[1] - 1
    past = slice(t-8,t)
    all_fix = d["fixation"].clone()
    all_fix[:,warm:-1] = PE.C.CENTRES.to(p.device)[choice]
    full_b = torch.cat((torch.zeros_like(y[:,:1]),y[:,1::2][:,:-1],beliefs),1)
    assert full_b.shape[:2] == (n,L)
    pc,vc,ng = noise
    parts = []
    for start in range(0,n,2):
        rows = slice(start,start+2)
        fix = all_fix[rows]
        fine = model.perception.sharp(M.crop(d["frames"][rows],fix).flatten(0,1)).unflatten(0,(len(fix),L))
        prefix = cfg["data"]["context_prefix"]
        pad = lambda x: torch.cat((x[:,:1].expand(-1,prefix,*x.shape[2:]),x),1)
        state = mem.empty(len(fix),prefix,p.device)
        fix = pad(fix)
        uid,valid = pad(d["episode"][rows]),pad(d["valid"][rows])
        uid[:,:prefix],valid[:,:prefix] = -1,False
        run = mem.run(state,pad(d["position"][rows]),pad(d["ts"][rows]),fix,uid,valid,prefix)
        M.place_context(den,(pad(p[rows]),pad(fine),pad(v[rows])),pad(d["prev_action"][rows]),
                        (pad(model.belief.memory(full_b[rows])),pad(ri[rows])),fix,uid,valid,
                        run,cfg,torch.Generator(device=p.device).manual_seed(seed+776+start))
        parts.append({s:r[:,prefix+t-8:prefix+t+2].clone() for s,r in run.reads.items()})
    reads={s:torch.cat([item[s] for item in parts]) for s in parts[0]}
    fix = all_fix[:,past]
    fine = model.perception.sharp(M.crop(d["frames"][:,past],fix).flatten(0,1)).unflatten(0,(n,8))
    tc = cfg["edm"]["shortcut"]["context_signal"]
    code = M.shortcut_code(tc,den.k_max.bit_length()-1,den.k_max)
    read_past = M.PlaceReads(mem,{s:r[:,:8] for s,r in reads.items()})
    cache = GC.prefix_cache(den,(pc[:,past],tc/den.k_max*fine+ng[:,past],vc[:,past]),
                            torch.full_like(d["prev_action"][:,past],code),d["prev_action"][:,past],
                            (model.belief.memory(beliefs[:,-10:-2]),ri[:,past]),fix,read_past)
    idx = torch.arange(n,device=p.device)
    def read_at(j):
        return lambda f: GC.take_reads(mem,reads,idx,torch.full_like(idx,j),lambda x:x,f)
    scored = GC.scores(model,cfg,M.Percept(p,ng,v,d["fixation"]),d,ri,rs,idx,torch.full_like(idx,t),
                       choice[:,-1:],probe,seed,(pc[:,t:t+1],ng[:,t:t+1],vc[:,t:t+1]),
                       (model.belief.memory(beliefs[:,-2:-1]),ri[:,t:t+1]),cache,carry,read_at(8),read_at(9))
    return scored[:,0,1].float()


def adapt(memory, reciprocal, captured):
    src = inspect.getsource(PE.qualify)
    def replace(old,new):
        nonlocal src
        assert src.count(old)==1, old
        src=src.replace(old,new)
    replace('D.gather(episodes,recs)','D.gather(episodes,recs,sensor=cfg["memory"]["sensor"] if use_place else None)')
    if reciprocal:
        replace('draw*10_007','(draw//2)*10_007')
        replace('probe=torch.randint','if draw%2: tapes=tapes.flip(0)\n                probe=torch.randint')
    replace('arm.append((lp,cl,visual.float()))','''    alternate=with_archive(d,cfg,model,choice,y,b_,p,v,rs,reads,noise,visual,audit.carry,probe,t,seed) if use_place else visual
                arm.append((lp,cl,visual.float(),alternate.float()))'''.replace('\n                arm.append','\n                    arm.append'))
    replace('episode=batch[:,0],reward=', 'episode=batch[:,0],ending=np.array([j==episodes[i].T for i,j in batch]),reward=')
    replace('("lp","cl","visual"),arm[1]', '("lp","cl","visual","place_visual"),arm[1]')
    replace('cat=lambda k:', 'captured.extend(rows)\n    cat=lambda k:')
    ns=dict(vars(PE),use_place=memory,captured=captured,with_archive=with_archive)
    exec(compile(src,'<reviewed qualify>','exec'),ns)
    return ns["qualify"]


def aggregate(rows):
    def cat(k):return np.concatenate([row[k] for row in rows])
    ids=cat('episode')
    ended=cat('ending')
    rng=np.random.default_rng(1210)
    out={}
    for name,mask in (("interior",~ended),("ending",ended),("pooled",np.ones_like(ended))):
        game=ids[mask]
        _,inv=np.unique(game,return_inverse=True)
        take=rng.integers(inv.max()+1,size=(4000,inv.max()+1))
        def bounds(x,m):
            arr=x[mask]; valid=m[mask]
            sums=np.bincount(inv,weights=np.where(valid,arr,0).reshape(len(game),-1).sum(1))
            cnt=np.bincount(inv,weights=valid.reshape(len(game),-1).sum(1))
            if cnt.sum()==0:return None
            boot=sums[take].sum(1)/cnt[take].sum(1).clip(min=1)
            return dict(mean=float(sums.sum()/cnt.sum()),lower=float(np.quantile(boot,.05)),ci=np.quantile(boot,[.025,.975]).tolist(),rows=int(cnt.sum()))
        alive=~cat("end");rw=cat("reward")
        out[name]={k:bounds(x,m) for k,x,m in (
            ('visual',cat('visual'),np.ones_like(ids,bool)),('with_place',cat('place_visual'),np.ones_like(ids,bool)),
            ('place_minus_bypass',cat('place_visual')-cat('visual'),np.ones_like(ids,bool)),
            ('changed',cat('lp'),alive&(rw!=0)),('loss_reward',cat('lp'),alive&(rw<0)),
            ('gain_reward',cat('lp'),alive&(rw>0)),('zero_reward',cat('lp'),alive&(rw==0)),
            ('continued',cat('cl'),alive),('termination',cat('cl'),~alive))}
    return out


def main():
    arg=argparse.ArgumentParser()
    arg.add_argument('world',choices=('four','legacy'))
    arg.add_argument('head',choices=('trained','null','inverted','served'))
    arg.add_argument('--episodes',type=int,default=397)
    arg.add_argument('--draws',type=int,default=6)
    arg.add_argument('--reciprocal',action='store_true')
    arg.add_argument('--memory',action='store_true')
    a=arg.parse_args()
    assert not a.reciprocal or a.draws%2==0
    torch.set_num_threads(2); dev=torch.device('cuda')
    if a.world=='legacy':
        cfg,m=LEGACY.world(dev); state=LEGACY.load(LEGACY.EYE)["eye"]
    else:
        cfg=T.load_cfg()
        m=M.M0(cfg).to(dev).eval().requires_grad_(False)
        m.load_state_dict(LEGACY.load(SOURCE/"weights.pt")["model"])
        state=LEGACY.load(SOURCE/"eye.pt")
    cfg["fixation"]["predictive_eye"]["release"]["draws"]=a.draws
    episodes=D.load_split(cfg)["monitor"][:a.episodes]
    with tempfile.TemporaryDirectory() as temp:
        head=PE.Controller(m,cfg,temp,dev,1)
        if a.head!="null":
            head.candidate.load_state_dict(state["published" if a.head=="served" else "candidate"])
            for k in ("mean","std","scale"):getattr(head,k).copy_(state[k])
            if a.head=="inverted":
                with torch.no_grad():
                    head.candidate.head[-1].weight.neg_()
                    head.candidate.head[-1].bias.neg_()
        rows=[]
        f=adapt(a.memory,a.reciprocal,rows)
        start=time.perf_counter()
        readings=f(m,head,episodes)
        elapsed=time.perf_counter()-start
        out=dict(args=vars(a),seconds=elapsed,canonical=readings,by_cohort=aggregate(rows))
        name=f"{a.world}_{a.head}_{a.episodes}_{a.draws}_{int(a.reciprocal)}_{int(a.memory)}"
        (HERE/(name+".json")).write_text(json.dumps(out,indent=2)+"\n")
        print(name,round(elapsed,1),readings,flush=True)

if __name__=="__main__":
    main()
