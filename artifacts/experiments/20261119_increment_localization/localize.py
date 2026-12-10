"""CPU counterfactuals on action routing and local history in three frozen worlds."""
import argparse
import importlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from craftax.craftax_classic.constants import Action

from saccade import data as D, model as M, train as TR
from saccade.eval import s1 as S

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
CV = importlib.import_module("artifacts.experiments.20261106_determinant_curves.curves")
COHORTS = ("coal_1", "stone_2", "stone_1", "wood_unlock")
RUNS = {"f4":"20261106_p1f4","hud":"20261109_p1_hud_change","p15":"20261116_p15"}
DO, NOOP = Action.DO.value, Action.NOOP.value
P, DRAWS = 8, 4


def build():
    import jax.numpy as jnp
    labels = dict(np.load(S.LABELS/"s0_dev_labels.npz"))
    tr = CV.transitions(labels)
    source = json.loads((EXP/"20261119_p15_increment_audit/RECORD_BANK.json").read_text())
    _, _, _, step, render = D.RP.env_and_render()
    out = []
    for cohort in COHORTS:
        rng=np.random.default_rng(19112026)
        for j in np.sort(rng.choice(source[cohort]["j"],24,replace=False)):
            e,t=int(tr["ep"][j]),int(tr["t"][j])
            sh,sl=int(labels["ep_shard"][e]),int(labels["ep_slot"][e])
            state=D.RP.advance_to(sh,sl,t-1)
            key=D.RP._slot_keys(sh,sl)[1][t-1]
            alt=[step(key,state,jnp.asarray(a,jnp.int32))[1] for a in (NOOP,DO)]
            frames=np.stack([np.asarray(render(s)) for s in alt])
            saved=D.RP.episode_fields(sh,sl)
            assert np.array_equal(frames[1],saved["observations"][t].numpy())
            out.append((cohort,e,t,sh,sl,int(tr["cell"][j]),frames))
        print("bank", cohort, flush=True)
    np.savez_compressed(HERE/"bank.npz",kind=np.array([r[0] for r in out]),
                        rows=np.array([r[1:6] for r in out]),endpoints=np.stack([r[6] for r in out]))


def mamba3_cpu(self, inputs, carry, seq_idx=None, backend=None):
    """SISO recurrence in PyTorch, using the installed kernel's BF16 input casts.

    Equation 6 in Mamba-3 and the upstream step reference. This is an
    independent CPU approximation to the fused kernel's rounding order.
    """
    from mamba_ssm.modules.mamba3 import heavy_tail_activation

    assert seq_idx is None
    c=self.core
    z,x,k,q,ddt,da,trap,rate = c.in_proj(inputs).split(
        [c.d_inner,c.d_inner,c.d_state*c.num_bc_heads,c.d_state*c.num_bc_heads,
         c.nheads,c.nheads,c.nheads,c.num_rope_angles],dim=-1)
    def norm(a, n, bias):
        a=a.unflatten(-1,(c.num_bc_heads,c.d_state)).float()
        a=a*torch.rsqrt(a.square().mean(-1,keepdim=True)+n.eps)*n.weight.float()
        a=a.bfloat16().float()
        return a.repeat_interleave(c.nheads//c.num_bc_heads,dim=2)+bias.squeeze(1).float()
    q,k=norm(q,c.C_norm,c.C_bias),norm(k,c.B_norm,c.B_bias)
    x=x.unflatten(-1,(c.nheads,c.headdim)).bfloat16().float()
    d=F.softplus(ddt.float()+c.dt_bias.float())
    decay=(torch.clamp(-heavy_tail_activation(da.float()),max=-c.A_floor)*d).exp()
    mix=trap.bfloat16().float().sigmoid()
    rates=rate.bfloat16().float().tanh()*math.pi
    angle=(carry.angle[:,None]+(rates.unsqueeze(2)*d[...,None]).cumsum(1)).remainder(2*math.pi)
    qr,kr=(torch.cat([M.rope(a[...,:2*angle.shape[-1]],angle),a[...,2*angle.shape[-1]:]],-1) for a in (q,k))
    gamma=d*mix
    beta=d*(1-mix)*decay
    s,km,xm=carry.ssm,carry.k,carry.v
    out=[]
    for t in range(inputs.shape[1]):
        s=(s*decay[:,t,:,None,None]
           +(xm[...,None]*km[...,None,:])*beta[:,t,:,None,None]
           +(x[:,t,...,None]*kr[:,t,...,None,:])*gamma[:,t,:,None,None])
        y=(s*qr[:,t,...,None,:]).sum(-1)+c.D[None,:,None]*x[:,t]
        out.append(y)
        km,xm=kr[:,t],x[:,t]
    y=torch.stack(out,1).flatten(-2)
    if c.is_outproj_norm:
        zg=y*F.silu(z.float())
        y=zg*torch.rsqrt(zg.square().mean(-1,keepdim=True)+c.norm.eps)*c.norm.weight.float()
    else:
        y=y*F.silu(z.float())
    return c.out_proj(y.to(inputs.dtype)), M.Mamba3Carry(angle[:,-1],s,km,xm)


def load(world,k):
    path=EXP/RUNS[world]/f"run/ckpt_{k:02d}.pt"
    ck=torch.load(path,mmap=True,map_location="cpu",weights_only=False)
    cfg=ck["cfg"]
    cfg["belief"]["backend"]="reference"
    model=M.M0(cfg).eval().requires_grad_(False)
    model.load_state_dict(ck["model"])
    return model,cfg,TR.file_sha256(path)


def history_frames(model, cfg, row, endpoints):
    _,t,sh,sl,_=map(int,row)
    ep=D.RP.episode_fields(sh,sl)
    rng=np.random.default_rng([cfg["p1"]["monitor"]["fixed_fixation_seed"],sh,sl])
    fix=torch.as_tensor(D.fixation_prior(rng,(t+1,))).long()
    p,g,v=(torch.cat(parts)[None] for parts in zip(*[model.perception(fr,fx).parts() for fr,fx in
        zip(ep["observations"][:t].split(256),fix[:t].split(256))]))
    hist=M.Percept(p,g,v,fix[None,:t])
    a=ep["actions_taken"][:t].long(); assert int(a[-1])==DO
    r=torch.cat([torch.zeros(1),ep["rewards"][:t-1].float()])[None]
    done=torch.cat([torch.zeros(1,dtype=torch.bool),ep["terminated"][:t-1]])[None]
    future=model.perception(torch.as_tensor(endpoints),fix[t:].expand(2,-1))
    return hist,a,r,done,fix,future


def record_tape(model,p,item_slot,remove_slot=None):
    if model.record is None:
        return None,None
    st=model.record.zero(1,"cpu")
    first=torch.zeros(1,p.shape[1],dtype=torch.bool)
    reads, raw=[],[]
    begin=max(0,p.shape[1]-P)
    for off in range(0,p.shape[1],64):
        a,b=model.record.scan(p[:,off:off+64],first[:,off:off+64],st)
        st=b[:,-1].clone()
        if off+b.shape[1]>begin:
            raw.append(a[:,max(0,begin-off):].clone())
        if remove_slot is not None:
            b[:,:,remove_slot]=0.
        reads.append(model.belief.record_in(b))
    return torch.cat(reads,1),torch.cat(raw+[st[:,None]],1)


def belief_tape(model, hist, actions, rewards, done, reads):
    n=hist.p.shape[1]
    emb=S.embed(model,hist,reads)
    act=actions[None].repeat(2,1)
    act[:, -1]=torch.tensor([NOOP,DO])
    x=model.belief.tokens(emb.expand(2,-1,-1),rewards.expand(2,-1),done.expand(2,-1),act)
    y,_=model.belief(x,model.belief.initial(2,"cpu"))
    before=torch.cat([torch.zeros_like(y[:,:1]),y[:,1::2][:,:-1]],1)
    return model.belief.memory(before[0,-P:]),model.belief.memory(y[:,-1])


def restore_record_read(model, item_slot, scale, center):
    if item_slot is None:
        return None
    def hook(module,inputs,out):
        result=out.clone()
        signal=out[...,item_slot,:]
        if center:
            baseline=module[2](module[1](module[0](torch.zeros_like(inputs[0][...,item_slot,:]))))
            signal=signal-baseline
            result[...,item_slot,:]=baseline+scale*signal
        else:
            result[...,item_slot,:]=scale*signal
        return result
    return model.denoiser.record_read.register_forward_hook(hook)


def physical(model,cfg,hist,a,fix,m_prev,m_now,rec,den_slot,condition,gen,head_step,
             *, record_scale=0., include_lighting=False, center_record=False):
    """Repeated factual contexts and paired random noise, using production physical stages only."""
    den=model.denoiser
    count=len(condition)*DRAWS
    rep=lambda x:x.expand(count,*x.shape[1:])
    context_rep=lambda x:x.expand(DRAWS,*x.shape[1:])
    handle=restore_record_read(model,den_slot,record_scale,center_record)
    try:
        cache=den.new_cache()
        past=torch.cat([torch.tensor([-1]),a[:-1]])
        for i in range(P):
            x=tuple(context_rep(z[:,-P:][:,i:i+1]) for z in hist.parts())
            mm=context_rep(m_prev[None,i:i+1])
            mem=mm if rec is None else (mm,context_rep(rec[:,i:i+1]))
            cache=M.context_pass(den,x,past[-P+i].expand(DRAWS,1),mem,
                                 context_rep(fix[None,-P-1+i:-P+i]),cache,cfg,gen)
        cache={"t":cache["t"],"kv":[tuple(z.repeat(len(condition),*([1]*(z.ndim-1))) for z in kv)
                                   for kv in cache["kv"]]}
        f=fix[-1].expand(count,1,2)
        action=torch.as_tensor([a for a,_ in condition]).repeat_interleave(DRAWS)[:,None]
        index=torch.as_tensor([b for _,b in condition]).repeat_interleave(DRAWS)
        mem=m_now[index,None]
        if rec is not None:
            mem=(mem,rep(rec[:,-1:]))
        shapes=tuple(z.shape[2:] for z in hist.parts())
        rand=lambda shape:torch.randn((DRAWS,1,*shape),generator=gen).repeat(len(condition), *([1]*(len(shape)+1)))
        p,v=rand(shapes[0]),rand(shapes[2])
        g=torch.zeros(count,1,*shapes[1])
        ramp, lev, d=M.shortcut_ladder(cfg)
        cap=cfg["perception"]["periphery"]["tanh_clamp"]
        out=None
        for i,(s,tau) in enumerate(ramp):
            score=torch.full((count,1),M.shortcut_code(s,lev,den.k_max))
            z,_=den.step((p,g,v),score,action,mem,f,cache)
            if i==0:
                out=z[0][:,0]
            if head_step:
                return out,None
            p=p+(z[0].float().clamp(-cap,cap)-p)/(1-tau)*d
            v=v+(z[2].float().clamp(-cap,cap)-v)/(1-tau)*d
        return out,(p[:,0],v[:,0]) if include_lighting else p[:,0]
    finally:
        if handle:
            handle.remove()


def read_positions(latent,future,slots):
    anchor=future.p[0,slots]
    direction=future.p[1,slots]-anchor
    return ((latent[:,slots]-anchor)*direction).sum(-1)/direction.square().sum(-1).clamp_min(1e-8)


@torch.no_grad()
def run(world, step, cap, cohorts=COHORTS):
    M.FunctionalMamba3.forward=mamba3_cpu
    model,cfg,sha=load(world,step)
    final=step==10
    bank=np.load(HERE/"bank.npz")
    rays=bank["rows"]; endpoints=bank["endpoints"]; names=bank["kind"]
    conditions=[(NOOP,0),(DO,0),(NOOP,1),(DO,1)]
    if world=="p15":
        conditions=[(NOOP,0),(DO,1)]
    modes={k:[] for k in cohorts}
    count={k:0 for k in cohorts}
    for i,(item,row,ep) in enumerate(zip(names,rays,endpoints)):
        if item not in count or count[item]>=cap:
            continue
        count[item]+=1
        target=CV.MINING[item.split("_")[0]][2]
        sham=69 if target!=69 else 68
        hist,a,r,d,fix,future=history_frames(model,cfg,row,ep)
        reads,rec=record_tape(model,hist.p,target)
        shape={"native":(None,None)}
        if world=="p15":
            shape.update(direct_off=(target,None),via_mamba_off=(None,target),
                         both_off=(target,target),sham_both_off=(sham,sham))
        out={"episode":int(row[0]),"t":int(row[1]),"raw_digit_step":float((future.p[1,target]-future.p[0,target]).norm())}
        state={}
        for mode,(cut_d,cut_m) in shape.items():
            if cut_m not in state:
                these=reads if cut_m is None else record_tape(model,hist.p,target,cut_m)[0]
                state[cut_m]=belief_tape(model,hist,a,r,d,these)
            prev,bp=state[cut_m]
            first,last=physical(model,cfg,hist,a,fix,prev,bp,rec,cut_d,conditions,
                                torch.Generator().manual_seed(6111903+i),not final)
            stages={}
            for name,z in (("first",first),("last",last)):
                if z is not None:
                    vals=read_positions(z,future,[target,int(row[-1])]).reshape(len(conditions),DRAWS,2)
                    stages[name]={"move":vals.mean(1).tolist(),"above_midpoint":(vals>=.5).float().mean(1).tolist()}
            out[mode]=stages
        modes[item].append(out)
        if sum(count.values())%12==0:
            print(world,step,count,flush=True)
    condition_names=[("D" if a==DO else "N")+"/"+("D" if b else "N") for a,b in conditions]
    (HERE/f"{world}_{step:02d}_paired.json").write_text(json.dumps({"sha256":sha,"conditions":condition_names,
                "draws":DRAWS,"rows":modes},indent=1,allow_nan=False)+"\n")


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("mode", choices=("bank","f4","hud","p15"))
    ap.add_argument("--step",type=int,default=10)
    ap.add_argument("--cap",type=int,default=24)
    ap.add_argument("--cohort",choices=COHORTS,action="append")
    args=ap.parse_args()
    if args.mode=="bank":
        build()
    else:
        run(args.mode,args.step,args.cap,args.cohort or COHORTS)
