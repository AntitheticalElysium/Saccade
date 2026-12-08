"""Batch coarse Saccade samples and commit a single complete winning observation."""
from copy import deepcopy
import importlib
from math import sqrt
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

from saccade import model as M

from .motion_rank import MotionRank, RUN, motion

PLAY = importlib.import_module("artifacts.experiments.20261207_ap1p4_demo.play")
EVIDENCE = importlib.import_module("artifacts.experiments.20261207_ap1p4_demo.actor_evidence")


def across(x, n):
    return None if x is None else x.expand(n, *x.shape[1:])


def displacement(x, y):
    dx, dy = (y-x).unbind(-1)
    wrap = ((x[...,1]-140).abs()<=6)&((y[...,1]-140).abs()<=6)
    dx = torch.where(wrap,(dx+128)%256-128,dx)
    return torch.stack((dx,dy),-1)


class Judge:
    def __init__(self, reader, path, device, control=0., margin=0., lifecycle=0., dual=False, preserve_player=False,
                 phase_reader=None):
        self.player = deepcopy(reader.player).to(device)
        self.ghost = deepcopy(reader.ghosts).to(device)
        self.matrix = getattr(reader,"matrix",None)
        if self.matrix is not None:
            self.matrix = self.matrix.to(device)
            self.bias = reader.bias.to(device)
        self.head = EVIDENCE.Supplement(reader,path).head.to(device)
        self.grid = torch.stack((torch.arange(81,device=device)%9,torch.arange(81,device=device)//9),-1)
        self.control = control
        self.margin = margin
        self.lifecycle = lifecycle
        self.dual = dual
        self.preserve_player = preserve_player
        if control:
            self.motion = MotionRank().to(device).eval()
            self.motion.load_state_dict(torch.load(RUN/"motion.pt",map_location=device,weights_only=True))
        if lifecycle:
            from .phase_rank import PhaseRead
            from .phase_transition import PhaseTransition
            self.transition=PhaseTransition().to(device).eval()
            self.transition.load_state_dict(torch.load(RUN/"phase-transition.pt",weights_only=True,map_location=device))
            self.phase_net=(PhaseRead(phase_reader, reader) if phase_reader else PhaseRead()).net.to(device)
            self.phase=torch.zeros((),dtype=torch.long,device=device)
            self.age=torch.zeros((),device=device)
        self.weight = torch.tensor((1.,.21,.21,.21,.21),device=device)
        self.actor = torch.arange(5,device=device)
        self.anchor = None
        self.heading = torch.zeros((),dtype=torch.long,device=device)

    def mapped(self,p):
        return p if self.matrix is None else p@self.matrix+self.bias

    def locations(self,offset):
        return 32*(offset+self.grid)

    @torch.inference_mode()
    def support(self,p):
        """Player evidence shared by the conditional and null-action last lane."""
        with torch.autocast(p.device.type,enabled=False):
            logits,_=self.player(self.mapped(p[:,0].float()))
            q=(logits-logits.amax(-1,keepdim=True)).exp()[:,:81].amax(0)
            q=torch.nn.functional.max_pool2d(q.reshape(1,1,9,9),3,stride=1,padding=1)
            return q.reshape(1,1,81,1)

    @torch.inference_mode()
    def begin(self,p):
        p=self.mapped(p.float()[None])
        l,o=self.player(p); gl,go,_,_=self.ghost(p)
        l=torch.cat((l[:,None],gl),1).softmax(-1)[0]
        o=torch.cat((o[:,None],go),1)[0]
        cell=l[:,:81].argmax(-1)
        self.anchor=self.locations(o)[self.actor,cell]
        self.seen=(l[self.actor,cell]>l[:,81])&(l[self.actor,cell]>.12)
        self.heading.zero_()
        if self.lifecycle:
            self.phase.zero_(); self.age.zero_()

    @torch.inference_mode()
    def select(self,p,h,command):
        with torch.autocast(p.device.type,enabled=False):
            logits,offset = self.head(h[:,0].float())
            prob=logits.softmax(-1)[...,:81]
            xy=self.locations(offset)
            # Use a second, independently fitted reader to anchor the player confidence.
            periphery=self.mapped(p[:,0].float())
            player,player_xy=self.player(periphery)
            if self.dual:
                ghost,ghost_xy,_,_=self.ghost(periphery)
                other=torch.cat((player[:,None],ghost),1).softmax(-1)[...,:81]
                other_xy=self.locations(torch.cat((player_xy[:,None],ghost_xy),1))
                prob=torch.cat((.65*prob,.35*other),-1)
                xy=torch.cat((xy,other_xy),-2)
            else:
                player=player.softmax(-1)[:,:81]
                blend=.7*prob[:,0]+.3*player
                prob=torch.cat((blend[:,None],prob[:,1:]),1)
            delta=displacement(self.anchor[None,:,None],xy)
            dist2=delta.square().sum(-1)
            spatial=torch.exp(-dist2/(2*10.**2))
            spatial=torch.where(self.seen[None,:,None],spatial,1.)
            local=prob * (.05 + .95*spatial)
            confidence = local.sum(-1)
            support_by_actor=(.09+.91*confidence).log()*self.weight
            player_score=support_by_actor[:,0]
            value=support_by_actor.sum(-1)
            if self.control and command:
                a = torch.as_tensor(command,device=p.device,dtype=torch.long)[None]
                direction=self.motion(self.anchor[0:1],self.heading[None],a).softmax(-1)[0]
                d=motion(delta[:,0]); support=direction[d]
                # The score can prefer a command-compatible motion. It cannot synthesize one.
                predict=(support * local[:,0]).sum(-1)/confidence[:,0].clamp_min(1e-8)
                control_score=self.seen[0]*self.control*(.12+.88*predict).log()
                player_score=player_score+control_score
                value=value+control_score
            if self.lifecycle:
                idx=local.argmax(-1)
                highest=xy.gather(2,idx[...,None,None].expand(-1,-1,1,2)).squeeze(2)
                prev_gap=displacement(self.anchor[0:1],self.anchor[1:]).norm(dim=-1).masked_fill(~self.seen[1:],64.).amin()
                next_gap=displacement(highest[:,0:1],highest[:,1:]).norm(dim=-1).masked_fill(confidence[:,1:]<=.16,64.).amin(-1)
                n=len(p)
                natural=self.transition(self.phase.expand(n),self.age.expand(n),prev_gap.expand(n),next_gap).softmax(-1)
                state=self.phase_net(h[:,0].float()).softmax(-1)
                agreement=(natural*state).sum(-1)
                value=value+self.lifecycle*(.12+.88*agreement).log()
            if self.preserve_player:
                # Actor continuity may break ties, but cannot win by making the player substantially less plausible.
                value=value.masked_fill(player_score<player_score.max()-.24,-torch.inf)
            index=value.argmax()
            pick=int(torch.where(value[index]-value[0]>=self.margin,index,0))
            idx=local[pick].argmax(-1)
            selected=xy[pick,self.actor,idx]
            found=confidence[pick]>.16
            moved=motion(displacement(self.anchor[0],selected[0]))
            self.heading=torch.where(found[0]&self.seen[0]&(moved!=0),moved,self.heading)
            self.anchor=torch.where(found[:,None],selected,self.anchor)
            self.seen=found
            if self.lifecycle:
                new=torch.where(state[pick].amax()>.65,state[pick].argmax(),self.phase)
                self.age=torch.where(new==self.phase,self.age+1,0.)
                self.phase=new
        return pick


class Proposals:
    """Preserve native RNG order in lane zero and use a separate generator for alternatives."""
    def __init__(self, judge, count, device, seed, correlation=.96, branch_guidance=0.):
        self.judge, self.count, self.rho = judge, count, correlation
        self.extra=torch.Generator(device=device).manual_seed(seed+1002371)
        self.past=[None,None]
        self.command=0
        self.pick=0
        self.hidden=None
        self.observe=None
        self.observe_pool=None
        self.observe_glimpse=None
        self.branch_guidance=branch_guidance

    def initial(self, shape, device, gen, i):
        raw=torch.randn((1,1,*shape),device=device,generator=gen)
        old=self.past[i]
        if old is not None:
            base=self.rho*old+sqrt(1-self.rho**2)*raw
        else:
            base=raw
        if self.count==1:
            return base
        extra=torch.randn((self.count-1,1,*shape),device=device,generator=self.extra)
        # Related draws preserve useful scene detail while exploring alternative motions.
        fraction = torch.linspace(.95,.55,self.count-1,device=device).reshape(-1,*[1]*(extra.ndim-1))
        other=fraction*base+(1-fraction.square()).sqrt()*extra
        return torch.cat((base,other),0)

    def sample(self, den, shapes, action, memory, fix, cache, cfg, gen=None, choose=None, place=None):
        if action.shape != (1,1) or place is not None:
            raise ValueError("The demo proposal sampler requires one AP1-P4 stream")
        ladder, e, d = M.shortcut_ladder(cfg)
        dev=action.device
        k=den.k_max
        clamp=cfg["perception"]["periphery"]["tanh_clamp"]
        n=self.count
        guided=bool(self.branch_guidance and self.command and self.judge is not None)
        lanes=n+int(guided)
        code=lambda s,j,size:torch.full((size,1),M.shortcut_code(s,j,k),device=dev)
        move=lambda z,x,t:z+(x.float().clamp(-clamp,clamp)-z)/(1-t)*d
        p,v=[self.initial(shapes[j],dev,gen,i) for i,j in enumerate((0,2))]
        seeds=p,v
        g0=torch.zeros((n,1,*shapes[1]),device=dev)
        aa, ff=(across(t,lanes) for t in (action,fix))
        if guided:
            aa=aa.clone(); aa[-1]=-1
        mem=tuple(across(t,lanes) for t in memory)
        batched={"t":cache["t"],"kv":[tuple(across(t,lanes) for t in kv) for kv in cache["kv"]]}
        for it,(s,tau) in enumerate(ladder):
            capture=[]
            if it==len(ladder)-1:
                hook=den.out[0].register_forward_pre_hook(lambda _,a:capture.append(a[0].detach()))
            else:
                hook=None
            try:
                x=tuple(torch.cat((t,t[-1:]),0) for t in (p,g0,v)) if guided else (p,g0,v)
                out,_=den.step(x,code(s,e,lanes),aa,mem,ff,batched)
            finally:
                if hook is not None:
                    hook.remove()
            coarse=out[0][:n]
            if guided:
                pair=out[0][n-1:]
                changed=pair[:1]+self.branch_guidance*self.judge.support(pair)*(pair[:1]-pair[1:])
                coarse=torch.cat((coarse[:-1],changed),0)
            p,v=move(p,coarse,tau),move(v,out[2][:n],tau)
        self.pick=self.judge.select(p,capture[0][:n],self.command) if self.judge is not None else 0
        if self.observe is not None:
            self.observe(p[:,0],self.pick)
        if self.observe_pool is not None:
            self.observe_pool(p[:,0],capture[0][:n,0],self.pick)
        idx=slice(self.pick,self.pick+1)
        self.past=[t[idx].clone() for t in seeds]
        self.hidden=capture[0][self.pick,0]
        p,v=p[idx],v[idx]
        selected=choose(p,v) if choose is not None else None
        fix=fix if selected is None else selected
        context=cfg["edm"]["shortcut"]["context_signal"]
        pc,vc=((1-context/k)*torch.randn(x.shape,device=dev,generator=gen)+context/k*x for x in (p,v))
        g=torch.randn((1,1,*shapes[1]),device=dev,generator=gen)
        kept=[]
        for i,(s,tau) in enumerate(ladder):
            sc=code(s,e,1)
            fine=[]
            hook=(den.out[1].register_forward_pre_hook(lambda _,a:fine.append(a[0].detach()))
                  if self.observe_glimpse is not None and i==len(ladder)-1 else None)
            try:
                if i==0:
                    x=den.step((pc,g,vc),(code(context,k.bit_length()-1,1),sc),action,memory,fix,cache,kept)[0][1]
                else:
                    x=den.glimpse_step(g,sc,action,fix,cache,kept)
            finally:
                if hook is not None:
                    hook.remove()
            g=move(g,x,tau)
        if self.observe_glimpse is not None:
            self.observe_glimpse(p[0,0],self.hidden,g[0,0],fine[0][0,0],fix[0,0])
        parts=(p,g,v)
        return parts if selected is None else (parts,fix)


class Session(PLAY.Session):
    title="Saccade imagination (sustained)"

    def __init__(self, model,cfg,episodes,args,reader,count,control=0.,rho=.96,margin=0.,lifecycle=0.,eye=None,
                 branch_guidance=0.,dual=False,preserve_player=False):
        super().__init__(model,cfg,episodes,args.episode,args.prefix,args.seed)
        path=getattr(args,"hidden_reader",None) or Path(PLAY.__file__).parent/"run/reliability/hidden-reader-480.pt"
        phase_reader=getattr(args,"phase_reader",None)
        judge=Judge(reader,path,self.device,control,margin,lifecycle,dual,preserve_player,phase_reader) if count>1 else None
        if judge is not None:
            judge.begin(self.initial_tokens.to(self.device))
        self.proposals=Proposals(judge,count,self.device,args.seed,rho,branch_guidance)
        self.learned_eye, self.learned_share = None, 0.
        self.eye_enabled = getattr(args,"published_eye",False)
        self.learned_look = False
        self.mixture_rng = np.random.default_rng(args.seed+42291)
        self.fine = None
        if eye is not None:
            head,mean,std,temperature,self.learned_share=eye
            self.learned_eye=PLAY.OVERLAY.Eye(model,head,temperature,1.)
            self.mean,self.std=mean.to(self.device),std.to(self.device)
        if getattr(args,"capture_fine",False):
            self.proposals.observe_glimpse=self.capture_fine

    def capture_fine(self,p,h,g,gh,fix):
        self.fine=(g.float().cpu(),gh.float().cpu())

    def advance(self, command):
        t=perf_counter()
        self.proposals.command=command
        picked=self.learned_eye is not None and self.mixture_rng.random()<self.learned_share
        self.learned_look=picked and self.eye_enabled
        self.eye=self.learned_eye if self.learned_look else None
        with patch.object(M,"sample",self.proposals.sample):
            obs=self.step(command)
        full=PLAY.DisplayObservation(obs.tick,obs.periphery,obs.reward,obs.terminal,self.proposals.hidden.float().cpu(),
                                     *(self.fine or (None,None)))
        return full,self.last_fix,perf_counter()-t
