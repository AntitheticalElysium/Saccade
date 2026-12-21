"""AP1's predictive eye at the P1 controller boundary (AGENT.md decision 3 item 7).

The candidate look head learns throughout from the teacher's sparse counterfactual credit (gaze_credit.py), in shadow
until a release serves it. At each checkpoint the current candidate and the served head are tested at the inference
share on held-out windows (qualify), against an independent uniform tape and against each other; a candidate that
passes against uniform and is not worse than the served head is served (release). From the first release, training
acquisition mixes the served head's distribution at learned_share with uniform.
"""
from copy import deepcopy
from pathlib import Path
import json

import numpy as np
import torch
from torch.nn import functional as F

from saccade import chooser as C, data as D, gaze_credit as GC, model as M
from saccade.gaze_credit import CREDIT_TARGETS, Credit
from saccade.gaze_rollout import LookHead, Rollout

TRACE=np.dtype([("episode","<i8"),("time","<i4"),("window","u1"),("probability","<f4")])
GUARDS=("visual","reward","changed_reward","continued","termination")       # qualify's gating cohorts


def select_sites(chunk, model, prefix, n, rng):
    """Half uniform over eligible frames, half stratified by the next outcome, reward bin x continuation
    (20261207_eye_outcome_credit/teacher.py: 12 -> 557 terminal sites on the same budget)."""
    uid=chunk["episode"]
    good=chunk["valid"][:,:-1]&chunk["valid"][:,1:]&(uid[:,:-1]==uid[:,1:])&(chunk["ts"][:,:-1]>=prefix)
    good[:,:prefix]=False
    sites=np.stack(np.nonzero(good),1)
    n=min(n,len(sites))
    if not n:
        return sites[:0]
    low,high=np.split(rng.permutation(len(sites)),[n//2])
    lane,t=sites.T
    with torch.no_grad():
        r=torch.as_tensor(chunk["reward"][lane,t+1],device=model.outcome.bin_value.device)
        outcome=2*model.outcome.bin_of(r).cpu().numpy()+chunk["terminated"][lane,t+1]
    weight=1/np.bincount(outcome)[outcome[high]]
    return sites[np.r_[low,rng.choice(high,n-len(low),replace=False,p=weight/weight.sum())]]


class Controller:
    def __init__(self,model,cfg,out_dir,device,seed):
        self.model,self.cfg,self.device=model,cfg,device
        self.settings=dict(cfg["fixation"]["predictive_eye"])
        self.seed=int(seed)
        self.context=cfg["data"]["context_prefix"]
        if model.record is None or model.record.fovea or cfg["belief"].get("mixer")!="mamba3":
            raise ValueError("Predictive gaze requires the coarse spatial record and Mamba-3")
        if model.gaze_forecast is not None or "G5" in model.harmoniser.groups:
            raise ValueError("Remove the old chooser forecast and its loss group before enabling predictive gaze")
        recipe=self.settings
        if self.context!=8 or model.denoiser.window>self.context:
            raise ValueError("Predictive credit expects eight committed history frames")
        if min(recipe["label_interval"],recipe["sites"],recipe["bootstrap_sites"],recipe["replay_sites"],
               recipe["head_steps"],recipe["bootstrap_steps"],recipe["record_tile"]) < 1:
            raise ValueError("Predictive eye batch budgets and tile size must be positive")
        if recipe["replay_sites"]<recipe["bootstrap_sites"]:
            raise ValueError("The eye buffer needs room for its bootstrap cohort")
        if not 4<=recipe["bootstrap_alternatives"]<=len(C.CENTRES):
            raise ValueError("Bootstrap needs between four alternatives and all fixation windows")
        if not 0<recipe["learned_share"]<=recipe["inference_share"]<=1 or recipe["release"]["looks"]<9:
            raise ValueError("Shares in (0, 1]; a release window needs eight looks before its last")
        if recipe["release"]["draws"]<2 or recipe["release"]["draws"]%2:
            raise ValueError("Release comparisons come in reciprocal pairs")
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(self.seed+73091)
            width=2*model.denoiser.W
            self.candidate=LookHead(width).to(device)
            self.published=LookHead(width).to(device).eval().requires_grad_(False)
            self.published.load_state_dict(self.candidate.state_dict())
        self.opt=torch.optim.AdamW(self.candidate.parameters(),lr=recipe["lr"],weight_decay=.05)
        self.mean=torch.zeros(width,device=device)
        self.std=torch.ones(width,device=device)
        self.scale=torch.ones(2,device=device)
        self.mixture=torch.zeros((),device=device)
        self.temp=torch.full((),recipe["temperature"],device=device)
        self.rollout=Rollout(model,self.published,self.mean,self.std,self.temp,self.mixture,recipe["record_tile"],
                             cfg["p1"]["precision"]=="bf16_autocast")
        self.buffer=self.anchor=None
        self.version=self.served_version=self.updates=self.labelled=self.trace_rows=0
        self.initialized=False
        self.pending=None
        self.trace=Path(out_dir)/"predictive_gaze.bin"
        self.log=Path(out_dir)/"predictive_gaze.jsonl"
        if self.trace.exists() and self.trace.stat().st_size and not (Path(out_dir)/"latest.pt").exists():
            raise RuntimeError("Predictive gaze trace already exists without a recoverable world checkpoint")

    @torch.no_grad()
    def release(self,model,episodes,frames):
        """At a checkpoint: the candidate and the served head, each against uniform on the current world and against
        each other on the same tapes (qualify; Codex, 20261216_ap1_integration and _stability). The candidate is served
        when it passes every guard against uniform and is not credibly worse than the served head: no cohort's upper
        bound below minus its margin. Otherwise the served head stays, unless it is now credibly worse than uniform the
        same way, which returns training acquisition to uniform. An inconclusive candidate (a lower bound short of its
        margin, no harm shown) keeps the served head, with no further draws until a predeclared extension is studied:
        most of the visual variance is sampling within games, so more draws would narrow it (Codex's precision.json).
        The first serving switches acquisition to learned_share.
        Logged in predictive_gaze.jsonl."""
        if not self.initialized:
            return None
        r=self.settings["release"]
        margin=lambda k:r["visual_margin"] if k=="visual" else r["outcome_margin"]
        readings=qualify(model,self,episodes)
        worse=lambda q:q is not None and any(q[k] is not None and q[k]["upper"]<-margin(k) for k in GUARDS)
        passed=all(readings["candidate"][k] is not None and readings["candidate"][k]["lower"]>=-margin(k) for k in GUARDS) \
            and not worse(readings["versus"])
        status=("served" if passed else "worse than the served head" if worse(readings["versus"]) else
                "worse than uniform" if worse(readings["candidate"]) else "inconclusive")
        if passed:
            self.published.load_state_dict(self.candidate.state_dict())
            self.served_version=self.version
            self.mixture.fill_(self.settings["learned_share"])
        elif worse(readings["served"]):
            self.served_version=0
            self.mixture.zero_()
            status+="; served head withdrawn"
        with self.log.open("a") as f:
            f.write(json.dumps(dict(release_frames=frames,version=self.version,passed=passed,status=status,
                                    served_version=self.served_version,readings=readings))+"\n")
        print("eye release",json.dumps(dict(frames=frames,version=self.version,status=status,readings=readings)),flush=True)
        return passed

    def state(self):
        if self.pending is not None:
            raise RuntimeError("The predictive eye can checkpoint only between completed chunks")
        return dict(settings=self.settings,candidate=self.candidate.state_dict(),published=self.published.state_dict(),
                    optimizer=self.opt.state_dict(),mean=self.mean,std=self.std,scale=self.scale,
                    credit_targets=CREDIT_TARGETS,buffer=self.buffer,anchor=self.anchor,updates=self.updates,
                    labelled=self.labelled,version=self.version,served_version=self.served_version,
                    initialized=self.initialized,trace_rows=self.trace_rows,
                    log_bytes=self.log.stat().st_size if self.log.exists() else 0)

    def load_state(self,state):
        if state.get("credit_targets") != CREDIT_TARGETS:
            raise ValueError("Predictive gaze credit targets differ on resume")
        if state["settings"]!=self.settings:
            raise ValueError("Predictive gaze recipe differs on resume")
        self.candidate.load_state_dict(state["candidate"])
        self.published.load_state_dict(state["published"])
        self.opt.load_state_dict(state["optimizer"])
        for k in ("version","served_version","updates","labelled","initialized","trace_rows"):
            setattr(self,k,state[k])
        for k in ("mean","std","scale"):
            getattr(self,k).copy_(state[k])
        self.buffer=None if state["buffer"] is None else tuple(z.cpu() for z in state["buffer"])
        self.anchor=None if state["anchor"] is None else tuple(z.cpu() for z in state["anchor"])
        self.mixture.fill_(self.settings["learned_share"] if self.served_version else 0.)
        for path,size in ((self.trace,self.trace_rows*TRACE.itemsize),(self.log,state["log_bytes"])):
            if size and (not path.exists() or path.stat().st_size<size):
                raise RuntimeError(f"Incomplete predictive gaze log: {path}")
            if path.exists():
                with path.open("r+b") as f:
                    f.truncate(size)

    @torch.no_grad()
    def prepare(self,chunk,streams,carry,belief,record,frames,update):
        """The chunk's looks, before the world's update: the uniform prior tape in shadow (the look pass runs only on a
        teaching packet), the served mixture once released. Teaching packets never stop."""
        prefix=self.context
        after=frames+int(chunk["valid"][:,prefix:].sum())
        seed=self.seed*1_000_003+17*update
        start,interval=self.settings["label_after_frames"],self.settings["label_interval"]
        due=max(0,after-start)//interval>max(0,frames-start)//interval
        sites=select_sites(chunk,self.model,prefix,self.settings["sites"],np.random.default_rng(seed+1)) if due \
            else np.empty((0,2),int)
        alternatives=4 if self.initialized else self.settings["bootstrap_alternatives"]
        credit=Credit(chunk,sites,seed+2,self.device,alternatives=alternatives)
        prior=chunk["fixation"][:,prefix:]
        ix=(prior[...,0]-1)*7+(prior[...,1]-1)
        served=self.served_version>0
        if len(sites) or served:
            data={k:torch.as_tensor(chunk[k],device=self.device) for k in
                  ("frames","prev_action","first","valid","reward","terminated","action","position","world") if k in chunk}
            gen=torch.Generator(device=self.device).manual_seed(seed+3)
            u=torch.rand(ix.shape,device=self.device,dtype=torch.float64,generator=gen) if served else \
                (torch.as_tensor(ix,device=self.device,dtype=torch.float64)+.5)/len(C.CENTRES)
            choice,prob=self.rollout(data,prefix,carry,belief,record,u,
                                     self.cfg["edm"]["shortcut"]["context_signal"],seed+4,credit)
            choice,prob=choice.cpu().numpy(),prob.cpu().numpy()
            if not served and not np.array_equal(choice,ix):
                raise RuntimeError("A shadow eye changed the uniform fixation tape")
        else:
            choice=ix
            prob=np.full(ix.shape,1/len(C.CENTRES),dtype=np.float32)
        if served:
            fix=C.CENTRES[choice].numpy()
            chunk["fixation"][:,prefix:]=fix
            for i,hist in enumerate(streams.hist):
                streams.hist[i]=[(*row[:3],*map(int,fix[i,-len(hist)+j])) for j,row in enumerate(hist)]
        valid=chunk["valid"][:,prefix:]
        rows=np.empty(int(valid.sum()),dtype=TRACE)
        rows["episode"]=chunk["episode"][:,prefix:][valid]
        rows["time"]=chunk["ts"][:,prefix:][valid]
        rows["window"]=choice[valid]
        rows["probability"]=prob[valid]
        self.pending=credit,rows,seed+5

    def capture(self,rows):
        if self.pending is None or not self.pending[0].by_step:
            return None
        return lambda x,pa,mem,fix,place:self.pending[0].stage(rows,x,pa,mem,fix,place)

    def learn(self,frames):
        credit,trace,seed=self.pending
        labelled=credit.score(self.model,self.cfg)
        loss=None
        if labelled is not None:
            x,y=(z.detach().cpu() for z in labelled)
            self.labelled+=len(x)
            gen=torch.Generator().manual_seed(seed)
            if self.initialized:
                loss=self.fit((x,y),self.settings["head_steps"],gen,replay=self.anchor)
            else:
                old=self.buffer
                self.buffer=(x,y) if old is None else tuple(torch.cat((a,b))[-self.settings["replay_sites"]:]
                                                            for a,b in zip(old,(x,y)))
                if self.labelled>=self.settings["bootstrap_sites"]:
                    loss=self.fit(self.buffer,self.settings["bootstrap_steps"],gen,initialize=True)
                    self.initialized=True
                    self.anchor=self.buffer
                    self.buffer=None
        self.pending=None
        with self.trace.open("ab") as f:
            trace.tofile(f)
        self.trace_rows+=len(trace)
        with self.log.open("a") as f:
            f.write(json.dumps(dict(chunk_frames=frames,labels=self.labelled,version=self.version,
                                    served_version=self.served_version,learned_fraction=float(self.mixture),
                                    head_updates=self.updates,loss=loss))+"\n")

    def fit(self,rows,steps,gen,initialize=False,replay=None):
        """Fit normalized joint outcome and future visual credit with equal weight."""
        def tensors(cohort):
            x,y=(z.to(self.device).float() for z in cohort)
            return x,y-y.mean(1,keepdim=True)

        x,target=tensors(rows)
        if initialize:
            self.mean.copy_(x.mean((0,1)))
            self.std.copy_(x.std((0,1)).clamp_min(.02))
            self.scale.copy_(target.square().mean((0,1)).sqrt().clamp_min(.00001))
        x=(x-self.mean)/self.std
        target=target/self.scale
        if replay is not None:
            old_x,old_target=tensors(replay)
            old_x=(old_x-self.mean)/self.std
            old_target=old_target/self.scale

        def sample_loss(features,labels,count):
            i=torch.randint(len(features),(count,),generator=gen).to(self.device)
            pred=self.candidate(features[i])
            return ((pred-pred.mean(1,keepdim=True)-labels[i])**2).mean()

        for _ in range(steps):
            loss=sample_loss(x,target,32 if replay is None else 16)
            if replay is not None:
                loss=.5*(loss+sample_loss(old_x,old_target,16))
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.candidate.parameters(),1.0,error_if_nonfinite=True)
            self.opt.step()
        self.updates+=steps
        self.version+=1
        return float(loss.detach())


class Trace:
    """qualify's rollout audit: the predicted belief before each frame, and the Mamba carry before frame `last`."""
    def __init__(self,last):
        self.beliefs,self.last=[],last

    def before(self,t,carry,pred):
        self.beliefs.append(pred.clone())
        if t==self.last:
            self.carry=M.carry_rows(carry,torch.arange(len(pred),device=pred.device))

    def after(self,*args):
        pass


@torch.no_grad()
def qualify(model,eye,episodes):
    """The release test (AGENT.md decision 3 item 7; Codex's 20261208_ap1_handoff_speed/evaluate.py and
    20261207_ap1p4_finetune/eye_qualification.py). Held-out windows: each monitor episode's interior window and, when it
    terminates, its ending window. From a common warm-up at uniform looks, each arm acquires its own looks and belief:
    the candidate at the inference share, and uniform. Reciprocal pairs (Codex's review, 20261211_ap1_review): each
    pair's two independent tapes are scored in both assignments, the warm-up, diffusion noise and visual probe held, so
    a neutral eye cancels exactly. Scored per look: the forecasts of the next reward and of continuation; at the last
    look, the teacher's future visual credit for a probe window the arms share (gaze_credit.scores). Neither arm reads
    the place memory: the visual credit is the store-free diagnostic, labelled as such. The ordinary visual guard reads
    interior windows (an ending window's last look forecasts a terminal frame, logged as ending_visual). Once a head is
    served it runs too, on the candidate's tapes, so the two heads differ only by their weights. Returns per cohort the
    mean difference and its one-sided 95% bounds, resampling episodes: candidate minus uniform, served minus uniform
    and candidate minus served (None before the first release), and the panel's census."""
    r,cfg,dev,den=eye.settings["release"],eye.cfg,eye.device,model.denoiser
    share=eye.settings["inference_share"]
    warm,n=r["warm"],cfg["data"]["streams"]
    L=warm+r["looks"]+1
    tc=cfg["edm"]["shortcut"]["context_signal"]
    tau,code=tc/den.k_max,M.shortcut_code(tc,den.k_max.bit_length()-1,den.k_max)
    rng=np.random.default_rng(r["seed"])
    roots=[]                                                            # (episode, last frame, ending window)
    for i,ep in enumerate(episodes):
        if ep.T>=L:
            roots.append((i,int(rng.integers(L-1,ep.T)),0))
            if bool(D.episode_fields(ep)["terminated"][-1]):
                roots.append((i,ep.T,1))
    census=dict(episodes=len(episodes),too_short=sum(ep.T<L for ep in episodes),roots=len(roots),kept=len(roots)//n*n)
    roots=np.array(roots[:census["kept"]])
    autocast=torch.autocast(dev.type,torch.bfloat16,enabled=cfg["p1"]["precision"]=="bf16_autocast")
    fields=("reward","terminated","action")
    served,mixture=deepcopy(eye.published.state_dict()),eye.mixture.clone()
    heads=[(0.,None,0),(share,deepcopy(eye.candidate.state_dict()),1),(0.,None,1),(share,None,0)]
    if eye.served_version:                                              # the served head on the same tapes
        heads+=[(share,served,1),(share,None,0)]
    rows=[]
    try:
        for pair in range(r["draws"]//2):
            for b in range(0,len(roots),n):
                batch,seed=roots[b:b+n],r["seed"]*1_000_003+pair*10_007+b
                look=D.fixation_prior(np.random.default_rng(seed),(n,L))
                recs=[[(int(e),j+1,t,*xy) for t,xy in zip(range(end-L+1,end+1),look[j])] for j,(e,end,_) in enumerate(batch)]
                d={k:torch.as_tensor(v,device=dev) for k,v in D.gather(episodes,recs,sensor=cfg["memory"]["sensor"]).items()
                   if k!="target"}
                d["first"][:,0]=True
                gen=torch.Generator(device=dev).manual_seed(seed)
                tapes=torch.rand((2,n,L-warm),dtype=torch.float64,device=dev,generator=gen)
                probe=torch.randint(len(C.CENTRES),(n,),device=dev,generator=gen)
                with autocast:
                    p,v=model.perception.periphery(d["frames"])
                    g=model.perception.sharp(M.crop(d["frames"][:,:warm],d["fixation"][:,:warm]).flatten(0,1)).unflatten(0,(n,warm))
                    reads,rs=model.record.scan(model.record.input(p),d["first"],model.record.zero(n,dev))
                    emb=model.belief.percept_embed(M.Percept(p[:,:warm],g,v[:,:warm],d["fixation"][:,:warm]),rs[:,:warm])
                    y,carry=model.belief(model.belief.tokens(emb,*(d[k][:,:warm] for k in fields)),model.belief.initial(n,dev))
                belief=torch.zeros(n,warm+1,y.shape[-1],device=dev)
                belief[:,warm]=y[:,-1]
                noise=(tau*p+(1-tau)*torch.randn(p.shape,device=dev,generator=gen),
                       tau*v+(1-tau)*torch.randn(v.shape,device=dev,generator=gen),
                       (1-tau)*torch.randn((n,L,M.G,den.inp[1].in_features),device=dev,generator=gen))
                pc,vc,ng=noise
                t,past=L-2,slice(L-10,L-2)
                rw,end=d["reward"][:,warm+1:],d["terminated"][:,warm+1:]
                arm=[]                          # uniform A, candidate B, uniform B, candidate A (+ served B, served A)
                for share_,head,tape in ((s,h,tapes[i]) for s,h,i in heads):
                    if head is not None:
                        eye.published.load_state_dict(head)
                    eye.mixture.fill_(share_)
                    audit=Trace(t)
                    choice,_=eye.rollout(d,warm,carry,belief,model.record.zero(n,dev),tape,tc,seed,audit)
                    choice,b_=choice[:,:-1],torch.stack(audit.beliefs,1)          # looks at, beliefs before warm..L-2 / L-1
                    with autocast:
                        h=model.outcome.features(b_[:,1:],None)
                        lp=model.outcome.reward_logp(h,rw).float()
                        cl=F.logsigmoid(torch.where(end,-1.,1.)*model.outcome.cont_logit(h,rw).float())
                        xy=eye.rollout.centres[choice[:,-9:-1]]
                        fine=model.perception.sharp(M.crop(d["frames"][:,past],xy).flatten(0,1)).unflatten(0,(n,8))
                        cache=GC.prefix_cache(den,(pc[:,past],tau*fine+ng[:,past],vc[:,past]),
                                              torch.full_like(d["prev_action"][:,past],code),d["prev_action"][:,past],
                                              (model.belief.memory(b_[:,-10:-2]),reads[:,past]),xy,None,d["position"][:,past])
                        idx=torch.arange(n,device=dev)
                        visual=GC.scores(model,cfg,M.Percept(p,ng,v,d["fixation"]),d,reads,rs,idx,torch.full_like(idx,t),
                                         choice[:,-1:],probe,seed,(pc[:,t:t+1],ng[:,t:t+1],vc[:,t:t+1]),
                                         (model.belief.memory(b_[:,-2:-1]),reads[:,t:t+1]),cache,audit.carry)[:,0,1]
                    arm.append((lp,cl,visual.float()))
                for j,(u_,c_) in enumerate(((arm[0],arm[1]),(arm[2],arm[3]))):
                    row=dict(episode=batch[:,0],ending=batch[:,2]==1,reward=rw.cpu().numpy(),end=end.cpu().numpy(),
                             **{k:(c-u).cpu().numpy() for k,c,u in zip(("lp","cl","visual"),c_,u_)})
                    if len(arm)>4:
                        row.update({"served_"+k:(s-u).cpu().numpy() for k,s,u in zip(("lp","cl","visual"),arm[4+j],u_)})
                    rows.append(row)
    finally:
        eye.published.load_state_dict(served)
        eye.mixture.copy_(mixture)
    cat=lambda k:np.concatenate([q[k] for q in rows])
    games,rw,end,ending=cat("episode"),cat("reward"),cat("end"),cat("ending")
    each,alive=np.repeat(games,rw.shape[1]),~end

    def lower(values,ids,keep):
        values,ids=values.reshape(-1)[keep.reshape(-1)],ids[keep.reshape(-1)]
        u,inv=np.unique(ids,return_inverse=True)
        if len(u)<2:
            return None
        sums,counts=np.bincount(inv,values,len(u)),np.bincount(inv,minlength=len(u))
        pick=np.random.default_rng(r["seed"]).integers(len(u),size=(r["bootstrap"],len(u)))
        low,high=np.quantile(sums[pick].sum(1)/counts[pick].sum(1),[.05,.95])
        return dict(mean=float(values.mean()),lower=float(low),upper=float(high),episodes=len(u),events=len(values))

    def cohorts(lp,cl,visual):
        return dict(visual=lower(visual,games,~ending),ending_visual=lower(visual,games,ending),
                    reward=lower(lp,each,alive&(rw==0)),changed_reward=lower(lp,each,alive&(rw!=0)),
                    continued=lower(cl,each,alive),termination=lower(cl,each,end))
    c=[cat(k) for k in ("lp","cl","visual")]
    if "served_lp" not in rows[0]:
        return dict(candidate=cohorts(*c),served=None,versus=None,census=census)
    s=[cat("served_"+k) for k in ("lp","cl","visual")]
    return dict(candidate=cohorts(*c),served=cohorts(*s),versus=cohorts(*(a-b for a,b in zip(c,s))),census=census)
