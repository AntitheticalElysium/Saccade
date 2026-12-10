"""Cross-episode CPU terrain decoding at pre-observation archived reentries."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

import memory_dialogue_20261210 as A
from saccade import data as D, model as M, train as T
from saccade.eval import s1 as S


HERE = Path(__file__).resolve().parent
TMAX = 80
OFF = np.stack(np.meshgrid(np.arange(7)-3,np.arange(9)-4,indexing="ij"),-1).reshape(63,2)


def cohort(g):
    last, ret = {}, {}
    for t in range(TMAX):
        for j,(yy,xx) in enumerate(g.pos[t]+OFF):
            if not (0<=yy<64 and 0<=xx<64):
                continue
            key = (yy,xx)
            clear = (j!=31 and not g.mob[t,j])
            kind = int(g.terrain[t,j])
            if key in last:
                old,visible,previous = last[key]
                if t-old>=9 and clear and visible and previous==kind:
                    ret.setdefault(t,[]).append((j,kind))
            last[key] = (t,clear,kind)
    return ret


def game(labels,offset,e):
    sl = slice(offset[e],offset[e]+TMAX)
    pos = labels["s_pos"][sl].astype(int)
    mob = np.zeros((TMAX,7,9),bool)
    for k in ("cows","skeletons","zombies","arrows"):
        dy,dx = (labels[f"s_{k}_p"][sl].astype(int)-pos[:,None,:]).transpose(2,0,1)
        ti,mi = np.nonzero(labels[f"s_{k}_m"][sl] & (abs(dy)<=3) & (abs(dx)<=4))
        mob[ti,dy[ti,mi]+3,dx[ti,mi]+4] = True
    return SimpleNamespace(pos=pos, mob=mob.reshape(TMAX,-1), terrain=labels["s_view"][sl].reshape(TMAX,-1),
                           light=labels["s_light"][sl])


@torch.no_grad()
def collect(world,cfg,name,count,seed):
    with np.load(S.LABELS/f"s0_{name}_labels.npz") as z:
        keys = ("s_pos","s_view","s_light","ep_T","ep_shard","ep_slot",*(f"s_{k}_{s}" for k in
                ("cows","skeletons","zombies","arrows") for s in ("m","p")))
        lab = {k:z[k] for k in keys}
    eps = S.episodes(lab)
    offsets = np.r_[0,np.cumsum(lab["ep_T"]+1)]
    u = np.random.default_rng(seed)
    ids = u.choice(np.flatnonzero(lab["ep_T"]>=TMAX), count, replace=False)
    games = {e:game(lab,offsets,e) for e in ids}
    panel = {e:cohort(games[e]) for e in ids}
    data = {}
    def save(key,value):
        if torch.is_tensor(value):
            value = value.numpy()
        data.setdefault(key,[]).append(np.asarray(value))
    den = world.denoiser
    mem = den.place
    for start in range(0,len(ids),4):
        lanes = ids[start:start+4]
        n = len(lanes)
        rows = [[(ei,i+1,t,*u.integers(1,8,2)) for t in range(TMAX)] for i,ei in enumerate(lanes)]
        c = T.tensors(D.gather(eps,rows,sensor=cfg["memory"]["sensor"]),A.CPU)
        obs = world.perception(c["frames"],c["fixation"])
        rin,rs = world.record.scan(obs.p,c["first"],world.record.zero(n,A.CPU))
        seq = world.belief.tokens(world.belief.percept_embed(obs,rs),*(c[k] for k in ("reward","terminated","action")))
        y,_ = world.belief(seq,world.belief.initial(n,A.CPU))
        before = torch.cat((torch.zeros_like(y[:,:1]),y[:,1::2][:,:-1]),1)
        cond = world.belief.memory(before)
        store = M.PlaceStream(mem,n,A.CPU)
        cache = den.new_cache()
        noises = torch.Generator().manual_seed(3541+start+seed)
        for t in range(TMAX):
            sl = slice(t,t+1)
            fix = obs.fix[:,sl]
            store.read(c["position"][:,sl],c["ts"][:,sl],c["episode"][:,sl],fix)
            entries = [(lane,e,j,kind) for lane,e in enumerate(lanes) for j,kind in panel[e].get(t,[])]
            if entries:
                lane,es,j,kind = np.array(entries).T
                direct = [v.reshape(n,M.SLOTS,mem.c)[lane,j] for v in store.values]
                phase = mem.location.phase(c["position"][:,sl])
                null = [(mem.feature(s,phase)@st.W2_0.T).reshape(n,M.SLOTS,mem.c)[lane,j] for s,st in enumerate(mem.stores)]
                disp = np.stack([games[e].pos[t]-games[e].pos[t-1] for e in es])
                cy,cx = j//9+disp[:,0], j%9+disp[:,1]
                neighbors = np.stack([np.clip(cy+y,0,6)*9+np.clip(cx+x,0,8) for y in (-1,0,1) for x in (-1,0,1)],1)
                save("episode",es)
                save("cell",j)
                save("t",np.full(len(es),t))
                save("light",[games[e].light[t-1] for e in es])
                save("motion",disp)
                save("target",kind)
                save("belief",before[lane,t])
                save("coarse",torch.cat((obs.p[lane[:,None],t-1,neighbors].flatten(1),rin[lane,t,j],
                                          obs.v[lane,t-1],torch.from_numpy(disp).float()),1))
                save("read",torch.cat(direct,1))
                save("empty",torch.cat(null,1))
            cache = M.context_pass(den,tuple(x[:,sl] for x in obs.parts()),c["prev_action"][:,sl],
                                   (cond[:,sl],rin[:,sl]),fix,cache,cfg,noises,place=store)
        print(name,start+n,"/",len(ids),flush=True)
    out = {k:np.concatenate(v) for k,v in data.items()}
    out["uid"] = np.array([[eps[e].shard,eps[e].slot] for e in ids])
    return out


def wrong(d):
    # Match screen cell & displacement, prefer similar light, always a distinct episode. No label access.
    n = len(d["cell"])
    cols = np.arange(n)
    donors=[]
    for i in range(n):
        candidates = cols[d["episode"]!=d["episode"][i]]
        score = (100*(d["cell"][candidates]!=d["cell"][i])+10*np.abs(d["motion"][candidates]-d["motion"][i]).sum(1)
                 +abs(d["light"][candidates]-d["light"][i])+1e-6*((candidates*31+i*17)%149))
        donors.append(candidates[score.argmin()])
    ix = np.array(donors)
    return d["read"][ix], dict(same_cell=float(np.mean(d["cell"][ix]==d["cell"])),
        same_motion=float(np.mean((d["motion"][ix]==d["motion"]).all(1))),same_class=float(np.mean(d["target"][ix]==d["target"])),
        mean_light_error=float(np.mean(abs(d["light"][ix]-d["light"]))))


def assess(train,dev):
    for d in (train,dev):
        d["wrong"],d["donor"] = wrong(d)
        d["screen"] = np.eye(63,dtype=np.float32)[d["cell"]]
    assert not (set(map(tuple,train["uid"])) & set(map(tuple,dev["uid"])))
    groups = np.unique(dev["episode"])
    trials = np.random.default_rng(12451).choice(groups,(3000,len(groups)))
    labels = np.unique(train["target"]).tolist()
    classes = max(labels+dev["target"].tolist())+1
    def inputs(d,keys):
        return torch.from_numpy(np.concatenate([d[k] for k in keys],1)).float()
    def fit(keys,donor_keys=()):
        x = inputs(train,keys)
        mu,std = x.mean(0),x.std(0).clamp_min(.01)
        x=(x-mu)/std
        torch.manual_seed(1234)
        net = torch.nn.Sequential(torch.nn.Linear(x.shape[1],64),torch.nn.LayerNorm(64),torch.nn.GELU(),
                                  torch.nn.Linear(64,classes))
        opt = torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.01)
        y=torch.from_numpy(train["target"]).long()
        gen = torch.Generator().manual_seed(182)
        for step in range(350):
            i = torch.randint(len(x),(128,),generator=gen)
            F.cross_entropy(net(x[i]),y[i]).backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
        def score(ks):
            with torch.no_grad():
                logits = net((inputs(dev,ks)-mu)/std)
            return (logits.argmax(-1).numpy()==dev["target"]).astype(float)
        return [score(ks) for ks in (keys,*donor_keys)]
    b = ["screen","belief"]
    c = [*b,"coarse"]
    outcomes = {"belief":fit(b)[0],"without_read":fit(c)[0],"trained_wrong":fit([*c,"wrong"])[0]}
    outcomes["correct"],outcomes["empty"],outcomes["wrong"] = fit([*c,"read"],[[*c,"empty"],[*c,"wrong"]])
    def mean(x):
        means={g:x[dev["episode"]==g].mean() for g in groups}
        boot=np.vectorize(means.get)(trials).mean(1)
        return [float(np.mean(list(means.values()))),*np.quantile(boot,[.025,.975]).tolist()]
    return dict(train_rows=len(train["target"]),dev_rows=len(dev["target"]),
                train_sampled_eps=len(train["uid"]),dev_sampled_eps=len(dev["uid"]),dev_scored_eps=len(groups),
                dev_class_counts={int(k):int((dev["target"]==k).sum()) for k in np.unique(dev["target"])},
                train_donors=train["donor"],dev_donors=dev["donor"],episodes_zero_overlap=True,
                episode_macro_accuracy={k:mean(v) for k,v in outcomes.items()},
                episode_macro_paired_gain={k:mean(outcomes["correct"]-v) for k,v in outcomes.items() if k!="correct"},
                cell_micro_accuracy={k:v.mean() for k,v in outcomes.items()},
                per_class_accuracy={k:{int(y):v[dev["target"]==y].mean() for y in np.unique(dev["target"])} for k,v in outcomes.items()})


if __name__=="__main__":
    torch.set_num_threads(2)
    world,cfg,*_=A.load()
    tr=collect(world,cfg,"train400",40,152)
    dv=collect(world,cfg,"dev",24,242)
    result=assess(tr,dv)
    (HERE/"run/archive_decoder_20261210.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result),flush=True)
