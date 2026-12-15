"""Native gaze credit on matched archived reentries under intact or empty place reads."""
import argparse
import json
import numpy as np
import torch

import memory_dialogue_20261210 as A
from saccade import chooser as C, data as D, gaze_credit as G, model as M, train as T
from saccade.eval import s1 as S


@torch.no_grad()
def case_scores(world,cfg,ep,case,index):
    mem,den=world.denoiser.place,world.denoiser
    target=case["target"]
    t=target-1
    fix=np.full((target+1,2),4,dtype=int)
    fix[case["source"]]=C.CENTRES[A.choose_window(case["src"])].numpy()
    fix[target]=C.CENTRES[A.choose_window(case["dst"])].numpy()
    c=T.tensors(D.gather([ep],[[(0,1,j,*fix[j]) for j in range(target+1)]],sensor=cfg["memory"]["sensor"]),A.CPU)
    obs=world.perception(c["frames"],c["fixation"])
    ri,rs=world.record.scan(obs.p,c["first"],world.record.zero(1,A.CPU))
    tok=world.belief.tokens(world.belief.percept_embed(obs,rs),*(c[k] for k in ("reward","terminated","action")))
    y,carry=world.belief(tok[:,:2*t],world.belief.initial(1,A.CPU))
    pred=torch.cat([torch.zeros_like(y[:,:1]),y[:,1::2]],1)
    b=world.belief.memory(pred)
    cache=den.new_cache()
    stream=M.PlaceStream(mem,1,A.CPU)
    reads={}
    for j in range(target+1):
        sl=slice(j,j+1)
        focus=obs.fix[:,sl]
        pos=c["position"][:,sl]
        stream.read(pos,c["ts"][:,sl],c["episode"][:,sl],focus)
        if j>=t:
            phase=mem.location.phase(pos)
            reads[j]=[stream.values,[mem.feature(s,phase)@st.W2_0.T for s,st in enumerate(mem.stores)]]
        if j==target:
            break
        if j==t:
            before=dict(t=cache["t"],kv=list(cache["kv"]))
        cache=M.context_pass(den,tuple(x[:,sl] for x in obs.parts()),c["prev_action"][:,sl],
                             (b[:,sl],ri[:,sl]),focus,cache,cfg,torch.Generator().manual_seed(120364+j),place=stream)
    rng=np.random.default_rng(63813+index)
    windows=torch.from_numpy(rng.choice(49,12,replace=False))[None,:]
    probes={"uniform":int(rng.integers(49)), "focal":A.choose_window(case["dst"])}
    tau=cfg["edm"]["shortcut"]["context_signal"]/den.k_max
    idx=torch.tensor([0])
    tt=torch.tensor([t])
    def bind(v):
        return lambda w:M.PlaceReads(mem,{s:mem.tokens(value.expand(len(w),-1,-1),w) for s,value in enumerate(v)})
    ys={}
    for seed in range(2):
        gen=torch.Generator().manual_seed(20151+605*index+seed)
        noisy=M.context_noise((obs.p[:,t:t+1],torch.zeros_like(obs.g[:,t:t+1]),obs.v[:,t:t+1]),tau,gen)
        for region,probe in probes.items():
            for mode,at,after in (("full",0,0),("now_empty",1,0),("both_empty",1,1)):
                parts=[]
                for group in windows.split(4,dim=1):
                    score=G.scores(world,cfg,obs,c,ri,rs,idx,tt,group,torch.tensor([probe]),73810+33*index+seed,
                                   noisy,(b[:,t:t+1],ri[:,t:t+1]),before,carry,bind(reads[t][at]),bind(reads[target][after]))
                    parts.append(score[0])
                ys.setdefault(region,{}).setdefault(mode,[]).append(torch.cat(parts).tolist())
    return dict(case=index,root=[ep.shard,ep.slot],age=target-case["source"],candidate_windows=windows.tolist(),
                probes=probes, teacher=ys)


def summarize(rows,scale):
    ids=np.random.default_rng(71036).integers(len(rows),size=(4000,len(rows)))
    def avg(v):
        x=np.asarray(v)
        return [float(x.mean()),*np.quantile(x[ids].mean(1),[.025,.975]).tolist()]
    out={}
    for region in ("uniform","focal"):
        data={k:np.asarray([r["teacher"][region][k] for r in rows]) for k in ("full","now_empty","both_empty")}
        for k in ("now_empty","both_empty"):
            np.testing.assert_array_equal(data["full"][...,0],data[k][...,0])
        for metric in ("visual","joint"):
            z={k:(y[...,1] if metric=="visual" else (y/np.asarray(scale)).mean(-1)) for k,y in data.items()}
            # R x 2 matched draws x 12 candidate windows.
            for mode in ("now_empty","both_empty"):
                x,w=z["full"],z[mode]
                def evaluate(candidate,obs,draw):
                    action_id=candidate[:,draw].argmax(-1)
                    return obs[np.arange(len(obs)),1-draw,action_id]
                def gap(preference,a,b):
                    return np.mean([evaluate(a,preference,d)-evaluate(b,preference,d) for d in range(2)],axis=0)
                centered=lambda a:a-a.mean(-1,keepdims=True)
                out[f"{region}_{metric}_{mode}"]=dict(
                    same_draw_argmax_agreement=avg((x.argmax(-1)==w.argmax(-1)).mean(1)),
                    correct_repeat_argmax_agreement=avg(x[:,0].argmax(-1)==x[:,1].argmax(-1)),
                    centered_change_rms=avg(np.sqrt(np.square(centered(x)-centered(w)).mean((1,2)))),
                    centered_full_utility_rms=avg(np.sqrt((centered(x)**2).mean((1,2)))),
                    full_loss_when_using_empty_choice_crossdraw=avg(gap(x,x,w)),
                    empty_loss_when_using_full_choice_crossdraw=avg(gap(w,w,x)),
                    full_loss_when_using_empty_choice_samedraw=avg((x.max(-1)-np.take_along_axis(x,w.argmax(-1)[...,None],-1)[...,0]).mean(1)),
                    full_over_random_crossdraw=avg(np.mean([evaluate(x,x,d)-x[:,1-d].mean(-1) for d in range(2)],axis=0)))
    return out


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--count",type=int,default=18)
    args=parser.parse_args()
    torch.set_num_threads(2)
    world,cfg,_,eye=A.load()
    scale=eye["scale"].tolist()
    with np.load(S.LABELS/"s0_dev_labels.npz") as z:
        ids=np.sort(np.random.default_rng(120204).choice(np.flatnonzero(z["ep_T"]>=256),48,replace=False))
        eps=[D.Episode(int(z["ep_shard"][i]),int(z["ep_slot"][i]),int(z["ep_T"][i]),"") for i in ids]
    bank=json.loads((A.EXPS/"20261203_fine_memory_danger/run/spatial_rows.json").read_text())
    chosen=np.random.default_rng(20261210).permutation(len(bank))[:args.count]
    rows=[]
    for i in chosen:
        case=bank[i]
        rows.append(case_scores(world,cfg,eps[case["ep"]],case,int(i)))
        result=dict(episodes=len(rows),scale=scale,rows=rows,summary=summarize(rows,scale))
        (A.HERE/"run/place_eye_teacher_20261210.json").write_text(json.dumps(result,indent=2)+"\n")
        print("episodes",len(rows),flush=True)
