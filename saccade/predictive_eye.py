"""Persistent predictive gaze at the P1 controller boundary.

A candidate learns in shadow. A publication uses held-out evidence from its
exact version, and advances the real acquisition mixture by one rung.
"""
from copy import deepcopy
from pathlib import Path
import json

import numpy as np
import torch

from saccade import chooser as C
from saccade.gaze_credit import CREDIT_TARGETS, Credit
from saccade.gaze_rollout import Head, Rollout

RAMP=(0.0,.2,.4,.6,.8)
TRACE=np.dtype([("episode","<i8"),("time","<i4"),("window","u1"),("probability","<f4")])


def recipe(base):
    """Opt-in candidate recipe. The default P1 recipe stays on its present controller."""
    cfg=deepcopy(base)
    cfg["heads"].pop("gaze_forecast",None)
    cfg["losses"]["groups"]=[g for g in cfg["losses"]["groups"] if g!="G5"]
    cfg["fixation"]={"predictive_eye":dict(label_after_frames=786432,release_after_frames=1024000,
                                          label_interval=4096,sites=16,bootstrap_sites=600,
                                          replay_sites=1024,bootstrap_steps=700,head_steps=4,
                                          bootstrap_alternatives=len(C.CENTRES),
                                          lr=2e-4,temperature=.125,record_tile=32,rare_loss_margin=0.)}
    return cfg


def select_sites(chunk, model, prefix, n, rng):
    """Half regular sites, then inverse-frequency sampling of recorded outcome bins."""
    uid=chunk["episode"]
    good=chunk["valid"][:,:-1]&chunk["valid"][:,1:]&(uid[:,:-1]==uid[:,1:])&(chunk["ts"][:,:-1]>=prefix)
    good[:,:prefix]=False
    sites=np.stack(np.nonzero(good),1)
    n=min(n,len(sites))
    if not n:
        return sites[:0]
    regular=n//2
    order=rng.permutation(len(sites))
    low=order[:regular]
    left=order[regular:]
    with torch.no_grad():
        r=torch.as_tensor(chunk["reward"][sites[:,0],sites[:,1]+1],device=model.outcome.bin_value.device)
        known=model.outcome.bin_of(r).cpu().numpy()
    count=np.bincount(known)
    weight=1/count[known[left]]
    high=rng.choice(left,n-regular,replace=False,p=weight/weight.sum())
    return sites[np.r_[low,high]]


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
        if not 4<=recipe.get("bootstrap_alternatives",4)<=len(C.CENTRES):
            raise ValueError("Bootstrap needs between four alternatives and all fixation windows")
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(self.seed+73091)
            width=2*model.denoiser.W
            self.candidate=Head(width).to(device)
            self.published=Head(width).to(device).eval().requires_grad_(False)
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
        self.version=self.served_version=self.rung=self.updates=self.labelled=self.trace_rows=0
        self.last_validation_frame=-1
        self.initialized=False
        self.pending=None
        self.trace=Path(out_dir)/"predictive_gaze.bin"
        self.log=Path(out_dir)/"predictive_gaze.jsonl"
        if self.trace.exists() and self.trace.stat().st_size and not (Path(out_dir)/"latest.pt").exists():
            raise RuntimeError("Predictive gaze trace already exists without a recoverable world checkpoint")

    @torch.no_grad()
    def publish(self,*,version,frames,visual_lower,rare_reward_lower):
        """Advance after an independent validation of exactly this candidate."""
        if not np.isfinite([visual_lower,rare_reward_lower]).all():
            raise ValueError("Validation bounds must be finite")
        if (not self.initialized or version!=self.version or frames<self.settings["release_after_frames"]
                or frames<=self.last_validation_frame):
            return False
        self.last_validation_frame=int(frames)
        if visual_lower<=0 or rare_reward_lower < -self.settings["rare_loss_margin"]:
            return False
        self.published.load_state_dict(self.candidate.state_dict())
        self.served_version=self.version
        self.rung=min(self.rung+1,len(RAMP)-1)
        self.mixture.fill_(RAMP[self.rung])
        return True

    def state(self):
        if self.pending is not None:
            raise RuntimeError("The predictive eye can checkpoint only between completed chunks")
        return dict(settings=self.settings,candidate=self.candidate.state_dict(),published=self.published.state_dict(),
                    optimizer=self.opt.state_dict(),mean=self.mean,std=self.std,scale=self.scale,
                    credit_targets=CREDIT_TARGETS,buffer=self.buffer,anchor=self.anchor,
                    rung=self.rung,updates=self.updates,labelled=self.labelled,version=self.version,
                    served_version=self.served_version,initialized=self.initialized,last_validation_frame=self.last_validation_frame,
                    trace_rows=self.trace_rows,log_bytes=self.log.stat().st_size if self.log.exists() else 0)

    def load_state(self,state):
        if state.get("credit_targets") != CREDIT_TARGETS:
            raise ValueError("Predictive gaze credit targets differ on resume")
        if state["settings"]!=self.settings:
            raise ValueError("Predictive gaze recipe differs on resume")
        self.candidate.load_state_dict(state["candidate"])
        self.published.load_state_dict(state["published"])
        self.opt.load_state_dict(state["optimizer"])
        for k in ("version","served_version","rung","updates","labelled","initialized","last_validation_frame","trace_rows"):
            setattr(self,k,state[k])
        for k in ("mean","std","scale"):
            getattr(self,k).copy_(state[k])
        self.buffer=None if state["buffer"] is None else tuple(z.cpu() for z in state["buffer"])
        self.anchor=None if state["anchor"] is None else tuple(z.cpu() for z in state["anchor"])
        self.mixture.fill_(RAMP[self.rung])
        for path,size in ((self.trace,self.trace_rows*TRACE.itemsize),(self.log,state["log_bytes"])):
            if size and (not path.exists() or path.stat().st_size<size):
                raise RuntimeError(f"Incomplete predictive gaze log: {path}")
            if path.exists():
                with path.open("r+b") as f:
                    f.truncate(size)

    @torch.no_grad()
    def prepare(self,chunk,streams,carry,belief,record,frames,update):
        prefix=self.context
        observed=int(chunk["valid"][:,prefix:].sum())
        after=frames+observed
        seed=self.seed*1_000_003+17*update
        batch_rng=np.random.default_rng(seed+1)
        start=self.settings["label_after_frames"]
        interval=self.settings["label_interval"]
        due=max(0,after-start)//interval>max(0,frames-start)//interval
        # Hold the exact fitted bootstrap until it has independent release evidence.
        due=due and (not self.initialized or self.rung>0)
        sites=select_sites(chunk,self.model,prefix,self.settings["sites"],batch_rng) if due else np.empty((0,2),int)
        alternatives=4 if self.initialized else self.settings.get("bootstrap_alternatives",4)
        credit=Credit(chunk,sites,seed+2,self.device,alternatives=alternatives)
        prior=chunk["fixation"][:,prefix:]
        ix=(prior[...,0]-1)*7+(prior[...,1]-1)
        if len(sites) or self.rung:
            data={k:torch.as_tensor(chunk[k],device=self.device) for k in
                  ("frames","prev_action","first","valid","reward","terminated","action")}
            gen=torch.Generator(device=self.device).manual_seed(seed+3)
            u=torch.rand(ix.shape,device=self.device,dtype=torch.float64,generator=gen) if self.rung else                 (torch.as_tensor(ix,device=self.device,dtype=torch.float64)+.5)/len(C.CENTRES)
            choice,prob=self.rollout(data,prefix,carry,belief,record,u,
                                     self.cfg["edm"]["shortcut"]["context_signal"],seed+4,credit)
            choice,prob=choice.cpu().numpy(),prob.cpu().numpy()
            if not self.rung and not np.array_equal(choice,ix):
                raise RuntimeError("A shadow eye changed the uniform fixation tape")
        else:
            choice=ix
            prob=np.full(ix.shape,1/len(C.CENTRES),dtype=np.float32)
        if self.rung:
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
                                    served_version=self.served_version,learned_fraction=RAMP[self.rung],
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
