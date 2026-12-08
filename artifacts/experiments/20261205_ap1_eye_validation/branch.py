"""Score sparse alternative looks using the actual pre-look state."""
import torch
from saccade import chooser as C, model as M


def subset_cache(cache, row, repeat):
    return dict(t=cache["t"],kv=[tuple(repeat(z[row]) for z in pair) for pair in cache["kv"]])


def take_reads(memory, reads, row, times, repeat, fix):
    """Re-place identical per-cell values at each hypothetical crop."""
    if reads is None:
        return None
    values = {s:repeat(torch.cat((r[row,times,None,:M.N],r[row,times,None,M.N+M.G:]),2).flatten(-2))
              for s,r in reads.items()}
    return M.PlaceReads(memory,{s:memory.tokens(v,fix) for s,v in values.items()})


def shared_source_cache(den,inputs,g,code,action,memory,fix,cache,rows,spread):
    """Commit counterfactual glimpses while sharing the source physical tokens."""
    n=len(rows)
    base=subset_cache(cache,rows,lambda z:z)
    keep=[]
    den.step(inputs,code[:1].expand(n,-1),action,memory,fix.reshape(n,-1,2)[:,:1],base,keep)
    ctx=subset_cache(cache,rows,spread)
    previous_action=spread(action)
    cells=M.window(fix[:,None])
    x=den.inp[1](g)+den.pos[cells]+den.kind[1]
    angle=torch.cat(((cells%M.GRID)[...,None]*den.f_space,(cells//M.GRID)[...,None]*den.f_space),-1)
    c=den.cond(code,previous_action)
    time=torch.full((len(fix),1,1),float(cache["t"]),device=x.device)*den.f_time
    new=[]
    for block,pair in zip(den.blocks,keep):
        key=tuple(spread(z) for z in pair)
        if block.temporal:
            x,kv=block(x,c,time,None,ctx["kv"][len(new)],pkv=key)
            new.append(kv)
        else:
            x=block(x,c,angle,pkv=key)[0]
    return den.commit(ctx,new)


@torch.no_grad()
def scores(model,cfg,obs,data,ri,rs,rows,t,windows,probe,seed,inputs,memory,cache,carry,
           place_now=None,place_next=None,future=None,share_source=False,teacher_state=None):
    den=model.denoiser
    device=rows.device
    k,tc=den.k_max,cfg["edm"]["shortcut"]["context_signal"]
    n=windows.shape[1]
    spread=lambda z:z.repeat_interleave(n,0)
    r,tt=spread(rows),spread(t)
    cp=C.CENTRES.to(device)
    focus=cp[windows.flatten()]
    pct=torch.full((len(r),1),M.shortcut_code(tc,k.bit_length()-1,k),device=device)
    # The branch only encodes the chosen crop, using the canonical fine encoder.
    if teacher_state is None:
        px=M.crop(data["frames"][r,tt],focus)
        c=px.permute(0,3,1,2).float()/127.5-1
        g=M.out_map(model.perception.fovea(c).flatten(2).transpose(1,2),model.perception.s)
        cur=M.Percept(obs.p[r,tt],g,obs.v[r,tt],focus)
        tok=model.belief.percept_embed(cur,rs[r,tt])
        tok=model.belief.tokens(tok[:,None],*(data[q][r,tt,None] for q in ("reward","terminated","action")))
        y,_=model.belief(tok,M.carry_rows(carry,r))
        rew=model.outcome.reward_logp(model.outcome.features(y[:,1],None),data["reward"][r,tt+1])
    else:
        g,y,rew=(z.flatten(0,1) for z in teacher_state)
    if share_source:
        if place_now is not None:
            raise ValueError("Benchmark source sharing before enabling the place-memory write/read path")
        ctx=shared_source_cache(den,inputs,spread(inputs[1])+(tc/k)*g[:,None],pct,
                                data["prev_action"][rows,t,None],memory,focus,cache,rows,spread)
    else:
        ctx=subset_cache(cache,rows,spread)
        now=place_now(focus[:,None]) if place_now is not None else None
        _,kv=den.step((spread(inputs[0]),spread(inputs[1])+(tc/k)*g[:,None],spread(inputs[2])),
                      pct,data["prev_action"][r,tt,None],tuple(spread(z) for z in memory),
                      focus[:,None],ctx,place=now)
        ctx=den.commit(ctx,kv)
    gen=torch.Generator(device=device).manual_seed(seed)
    def noise(x,signal):
        return spread(x*signal+torch.randn(x.shape,device=device,generator=gen)*(1-signal))
    nxt=lambda z:z[rows,t+1,None]
    x=(noise(nxt(obs.p),tc/k),noise(nxt(obs.g),0.0),noise(nxt(obs.v),tc/k)) if future is None \
        else tuple(spread(z) for z in future)
    target=cp[probe]
    targetfix=spread(target)[:,None]
    following=place_next(targetfix) if place_next is not None else None
    _,step,_=M.shortcut_ladder(cfg)
    qcode=torch.full_like(pct,M.shortcut_code(0,step,k))
    pred=den.step(x,(pct,qcode),data["prev_action"][r,tt+1,None],
                  (model.belief.memory(y[:,1:2]),ri[r,tt+1,None]),targetfix,ctx,place=following)[0][1]
    v=obs.v[r,tt+1]
    cells=M.window(targetfix[:,0])
    truth=spread(M.cell_pixels(M.crop(data["frames"][rows,t+1],target)))
    visual=-M.pixel_nll(*model.pixels(model.tsp.reconstruct(pred[:,0],v,cells),v,cells),truth).mean((-1,-2))
    return torch.stack((rew,visual),-1).reshape(len(rows),n,2)
