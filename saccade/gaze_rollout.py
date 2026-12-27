"""The current-frame eight-block gaze read with tiled, causal belief carry."""
from dataclasses import fields
from math import sqrt

import torch
from torch import nn
from torch.nn import functional as F

from saccade import fused as FU, model as M


class LookHead(nn.Module):
    """AP1's look token (AGENT.md decision 3 item 7; Codex, 20261207_ap1p4_joint_look/look.py): a learned query pools
    the windows' physical features [..., windows, width] into one scene token, which each window's joint-outcome and
    future-visual credit read with its own features. Nothing reads it back; the current glimpse is not an input."""
    def __init__(self, width, hidden):
        super().__init__()
        stem,head=hidden
        self.stem=nn.Sequential(nn.Linear(width,stem),nn.GELU())
        self.query=nn.Parameter(torch.randn(stem)*.02)
        self.head=nn.Sequential(nn.Linear(2*stem,head),nn.GELU(),nn.Linear(head,2))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self,windows):
        keys=self.stem(windows)
        link=(keys@self.query/sqrt(keys.shape[-1])).softmax(-1)
        token=(link.unsqueeze(-1)*keys).sum(-2,keepdim=True)
        return self.head(torch.cat((keys,token.expand_as(keys)),-1))


def probabilities(head, x, mean, std, temperature, mixture):
    p=(head((x.half().float()-mean)/std).sum(-1)/temperature).softmax(-1)
    return mixture*p+(1-mixture)/p.shape[-1]


def physical_base(den,p,v,record,code,prev):
    """What the frames' physical tokens begin with, and the layers' modulation; record: the cells' read of it (Denoiser.record_read)."""
    coarse=den.inp[0](p)+den.pos+den.kind[0]
    coarse=coarse+record.to(coarse.dtype)
    light=(den.inp[2](v)+den.kind[2]).unsqueeze(-2)
    cond=F.silu(den.cond(code,prev))
    return coarse,light,*(block.mod(cond).unsqueeze(2) for block in den.blocks)


def rotate(x,cos,sin):
    a,b=x.float().unflatten(-1,(-1,2)).unbind(-1)
    return torch.stack((a*cos-b*sin,a*sin+b*cos),-1).flatten(-2).to(x.dtype)


def current_tokens(den,base,belief,rotary,spatial):
    """The frame's physical tokens through the eight blocks, as Denoiser.step computes them for this frame alone.
    rotary: the spatial layers' (cos, sin); spatial: the temporal layers' per stream (spatial RoPE). On CUDA the
    norms, the modulation and the rotary run fused (fused.py); the code after them is the reference."""
    coarse,light,*mods=base
    x=torch.cat((coarse,light,belief+den.kind[3]),-2)
    mix=FU.eye_modulate                                                  # x*(1+m)+y, or x+m*y; fused on CUDA (fused.py)
    if FU.eye_ok(x):
        angles=[tuple(z.reshape(-1,*z.shape[-2:]).expand(len(x),-1,-1).contiguous() for z in pair) for pair in (rotary,spatial)]
        for blk,mod in zip(den.blocks,mods):
            shift,scale,gate,shift2,scale2,gate2=mod.chunk(6,-1)
            attn=blk.attn
            raw=attn.qkv(FU.eye_norm(x,scale,shift)).unflatten(-1,(3,attn.H,attn.hd))
            q,k=FU.eye_heads(raw,attn.qn.weight,attn.kn.weight,*angles[blk.temporal])
            x=mix(x,gate,attn.attend(*(z.transpose(-3,-2) for z in (q,k,raw.select(-3,2)))),True)
            x=mix(x,gate2,blk.down(FU.SwiGLU.apply(blk.gate_up(FU.eye_norm(x,scale2,shift2)))),True)
        return den.final_norm(x)[:,0,:M.N]
    for blk,mod in zip(den.blocks,mods):
        shift,scale,gate,shift2,scale2,gate2=mod.chunk(6,-1)
        h=mix(blk.n1(x),scale,shift,False)
        attn=blk.attn
        q,k,v=(z.transpose(-3,-2) for z in attn.qkv(h).unflatten(-1,(3,attn.H,attn.hd)).unbind(-3))
        q,k=attn.qn(q),attn.kn(k)
        angle=spatial if blk.temporal else rotary                        # one frame: its frame bands cancel, its cells'
        q,k=rotate(q,*angle),rotate(k,*angle)                            # location phases don't
        x=mix(x,gate,attn.attend(q,k,v),True)
        x=mix(x,gate2,blk.mlp(mix(blk.n2(x),scale2,shift2,False)),True)
    return den.final_norm(x)[:,0,:M.N]


def take_windows(tokens,windows):
    return torch.cat((tokens[:,windows[:,4]],tokens[:,windows].mean(-2)),-1)


def reset_carry(carry,first,fresh):
    """Mamba's state at a life's first frame; what it may ask of the world stays until a new world (fresh)."""
    def clear(x):
        mask=first.view(-1,*([1]*(x.ndim-1)))
        return torch.where(mask,torch.zeros_like(x),x)
    return tuple(c.reset(first,fresh) if isinstance(c,M.Past) else
                 type(c)(*(clear(getattr(c,f.name)) for f in fields(c))) for c in carry)


class Rollout:
    def __init__(self,model,head,mean,std,temperature,mixture,tile,autocast):
        self.model=model
        self.head,self.mean,self.std=head,mean,std
        self.temperature,self.mixture=temperature,mixture
        self.tile,self.autocast=tile,autocast
        self.device=mean.device
        self.centres=M.CENTRES.to(self.device)
        self.windows=M.WINDOWS.to(self.device)
        den=model.denoiser
        i=torch.arange(M.N,device=self.device)
        a=torch.cat(((i%M.GRID)[:,None]*den.f_space,(i//M.GRID)[:,None]*den.f_space),-1)
        angle=torch.cat((a,a.new_zeros((1+den.K,a.shape[-1]))),0)[None,None,None]
        self.rotary=angle.cos(),angle.sin()
        self.graphs={}

    def step(self,args,carry,base):
        """One frame in a compiled graph: the look, its probabilities, the belief predicted for the next frame, the carry, the
        windows' features and Mamba's state once it has taken the frame in. base: the frame's physical_base; empty when the
        looks are uniform and nobody asks for the features: then no window is scored (Codex, 20261226_query_speed/shadow.py)."""
        state=tuple(getattr(c,f.name) for c in carry for f in fields(c))
        inputs=(*args,*base,*state)
        if len(base) not in self.graphs:
            buffers=tuple(z.clone() for z in inputs)
            den=self.model.denoiser
            model=self.model
            schema=[(type(c),len(fields(c))) for c in carry]
            width=len(base)

            def run():
                raw,p,v,rst,pred,first,fresh,valid,reward,done,action,uniform,pos,*tail=buffers
                fixed=tail[:width]
                tail=tail[width:]
                carry=[]
                for cls,n in schema:
                    carry.append(cls(*tail[:n]))
                    tail=tail[n:]
                with torch.autocast("cuda",torch.bfloat16,enabled=self.autocast,cache_enabled=False):
                    feature,prob=pred,torch.full((len(uniform),len(self.centres)),1/len(self.centres),device=self.device)
                    if fixed:
                        memory=model.belief.memory((pred*(~first)[:,None])[:,None])
                        a=den.time_angles(pos.new_zeros((),dtype=torch.float),pos[:,None]).unsqueeze(-3)
                        feature=take_windows(current_tokens(den,fixed,memory,self.rotary,(a.cos(),a.sin())),self.windows)
                    with torch.autocast("cuda",enabled=False):
                        if fixed:
                            scored=probabilities(self.head,feature,self.mean,self.std,self.temperature,self.mixture)
                            prob=torch.where((valid&~first)[:,None],scored,prob)
                        look=torch.searchsorted(prob.double().cumsum(-1),uniform[:,None]).squeeze(-1).clamp_max(len(self.centres)-1)
                    fix=self.centres[look,None]
                    g=model.perception.sharp(M.crop(raw,fix[:,0]))[:,None]
                    emb=model.belief.percept_embed(M.Percept(p,g,v,fix),rst)
                    tok=model.belief.tokens(emb,reward,done,action)
                    z,state=model.belief(tok,reset_carry(carry,first,fresh),backend="contiguous")
                return look,prob,z[:,1],state,feature,z[:,0]

            stream=torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    run()
            torch.cuda.current_stream().wait_stream(stream)
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                output=run()
            self.graphs[len(base)]=graph,buffers,output
        graph,buffers,output=self.graphs[len(base)]
        torch._foreach_copy_(buffers,inputs)
        graph.replay()
        return output

    @torch.no_grad()
    def __call__(self,data,pre,carry,belief,record,uniform,context,seed,audit,store=None):
        """The looks at the frames from `pre` on, one after the other. store: the streams' memory, its last moment settled:
        what Mamba may ask is renewed from it as in training (train.believed), with these frames' moments filed as they are
        lived; None: it has nothing to ask."""
        den,mind=self.model.denoiser,self.model.belief.recollection
        with torch.autocast("cuda",torch.bfloat16,enabled=self.autocast):
            p,v=self.model.perception.periphery(data["frames"])
        tau=context/den.k_max
        code=torch.full_like(data["prev_action"],M.shortcut_code(context,den.k_max.bit_length()-1,den.k_max))
        gen=torch.Generator(device=self.device).manual_seed(seed)
        # Separate perception noise from the policy and world-training RNGs.
        pc=p*tau+(1-tau)*torch.randn(p.shape,device=self.device,generator=gen)
        vc=v*tau+(1-tau)*torch.randn(v.shape,device=self.device,generator=gen)
        g0=(1-tau)*torch.randn((*p.shape[:2],M.G,den.inp[1].in_features),device=self.device,generator=gen)
        pred=belief[:,pre]
        fresh=data["first"].clone()                                      # a life in the world of the one before keeps it
        fresh[:,1:]&=data["world"][:,1:]!=data["world"][:,:-1]
        selected,probability,lived=[],[],[]
        st=None if store is None else store.lanes(slice(None))
        needed=set(getattr(audit,"by_step",())) if not float(self.mixture) else range(p.shape[1])      # the frames whose windows someone reads
        for left in range(0,p.shape[1],self.tile):
            right=min(left+self.tile,p.shape[1])
            s=slice(left,right)
            with torch.autocast("cuda",torch.bfloat16,enabled=self.autocast):
                rin,rst=self.model.record.scan(p[:,s],data["first"][:,s],record)
                record=rst[:,-1].clone()
                base=physical_base(den,pc[:,s],vc[:,s],den.record_read(rin),code[:,s],data["prev_action"][:,s]) if any(left<=t<right for t in needed) else ()
                base=tuple(z.transpose(0,1).contiguous().unsqueeze(2) for z in base)
            for t in range(max(pre,left),right):
                if st is not None and (t-pre)%mind.every==0:
                    if t>pre:
                        a=t-mind.every
                        now,after=(torch.stack(z,1) for z in zip(*lived))
                        c={k:z[:,a-pre:t+1] for k,z in data.items()}
                        with torch.autocast("cuda",torch.bfloat16,enabled=self.autocast):
                            came=self.model.outcome.surprise(F.pad(after[:,:-1],(0,0,1,0)),c["reward"][:,pre:-1],c["terminated"][:,pre:-1])
                            den.place.file(st,M.Percept(p[:,a:t],None,v[:,a:t],None),{k:z[:,:-1] for k,z in c.items()},pre,now,came)
                            st.t+=mind.every
                            den.place.settle(st,c,-1,self.model.outcome.surprise(after[:,-1],c["reward"][:,-1],c["terminated"][:,-1]))
                        lived.clear()
                    with torch.autocast("cuda",torch.bfloat16,enabled=self.autocast):
                        carry=(*carry[:-1],mind.past(st,mind.room))
                prev=audit.before(t,carry,pred)
                sl=lambda q:q[:,t:t+1].contiguous()
                current=rst[:,t-left:t-left+1].contiguous()
                args=(data["frames"][:,t].contiguous(),sl(p),sl(v),current,pred,data["first"][:,t].contiguous(),
                      fresh[:,t].contiguous(),data["valid"][:,t].contiguous(),*(sl(data[k]) for k in ("reward","terminated","action")),
                      uniform[:,t-pre].contiguous(),data["position"][:,t].contiguous())
                look,pr,pred,carry,feat,state=self.step(args,carry,tuple(z[t-left] for z in base) if t in needed else ())
                if st is not None:
                    lived.append((state.clone(),pred.clone()))
                audit.after(t,prev,feat,(sl(pc),sl(g0),sl(vc)),current)
                selected.append(look.clone())
                probability.append(pr.gather(1,look[:,None]).squeeze(1))
            del rin,rst,base
        return torch.stack(selected,1),torch.stack(probability,1)


def look(eye,p,v,record,command,belief,u,pos):
    """One look, in life or in a dream: the frame's coarse view p, v as the context signal leaves it, with the cells' read of
    their record, Mamba's memory tokens for it, u [B, T] the draw and pos where the body is -> the window's centre."""
    den=eye.model.denoiser
    code=torch.full_like(command,M.shortcut_code(eye.context,den.k_max.bit_length()-1,den.k_max))
    base=physical_base(den,p,v,record,code,command)
    a=den.time_angles(pos.new_zeros((),dtype=torch.float),pos).unsqueeze(-3)          # the look pass's temporal rotations
    windows=take_windows(current_tokens(den,base,belief,eye.rotary,(a.cos(),a.sin())),eye.windows)
    with torch.autocast(p.device.type,enabled=False):
        prob=probabilities(eye.head,windows,eye.mean,eye.std,eye.temperature,eye.mixture)
        return eye.centres[torch.searchsorted(prob.double().cumsum(-1),u.contiguous()).clamp_max(len(eye.centres)-1)]


def published(model,state,cfg):
    """A checkpoint's published eye as it is used: at the inference share, or uniform if no release serves one."""
    r,dev=cfg["fixation"]["predictive_eye"],model.belief.memory_out.weight.device
    head=LookHead(2*cfg["denoiser"]["width"],r["hidden"]).to(dev).eval().requires_grad_(False)
    head.load_state_dict(state["published"])
    val=lambda x:torch.tensor(float(x),device=dev)
    eye=Rollout(model,head,state["mean"].to(dev),state["std"].to(dev),val(r["temperature"]),val(r["inference_share"]*bool(state["served_version"])),r["record_tile"],
                cfg["p1"]["precision"]=="bf16_autocast")
    eye.context=cfg["shortcut"]["context_signal"]
    return eye
