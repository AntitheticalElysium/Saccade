"""Cache-free C pilot from the score-split denoiser. Recent and historical observations share one read."""
import argparse
import importlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

U = importlib.import_module('artifacts.experiments.20261127_unified_cache.pilot')
PA, W, FR, PL, PR, S2, D, M, TR, DEV, SB = U.PA, U.W, U.FR, U.PL, U.PR, U.S2, U.D, U.M, U.TR, U.DEV, U.SB
OUT = Path(__file__).resolve().parent / 'run'
N, G, PH = M.N, M.G, W.PH
LIGHT = N
RECENT, OLD = 4, 4


def fetcher(mem, reserve=RECENT, strategy='entering', total=RECENT+OLD):
    """Use one fixed slot budget, with disjoint reserved and ranked observations."""
    if not 0 <= reserve <= min(RECENT, total) or total < 1 or strategy not in ('entering', 'learned'):
        raise ValueError((reserve, strategy, total))
    retrieve = total - reserve
    @torch.no_grad()
    def fetch(score, b, t, xq, belief, k, explore=0, gen=None, unc_now=None):
        fm = max(int(t.max()), 1)
        facts, ok, mc = mem.facts(b, t, xq, fm, unc_now, memcell=True)
        recent = t[:, None] - torch.arange(1, reserve+1, device=DEV)[None]
        recent_ok = (recent >= 0) & (mem.win[b[:, None], recent.clamp_min(0), 0] >= 0)
        eligible = ok & (torch.arange(fm, device=DEV)[None] < t[:, None]-reserve)
        quality = facts[..., 0].float() if strategy == 'entering' else score(facts, belief).float()
        rank = quality.masked_fill(~eligible, -torch.inf).flip(-1).argsort(dim=-1, descending=True, stable=True)
        old = fm - 1 - rank[:, :retrieve]
        old_ok = eligible.gather(1, old)
        if fm < retrieve:
            old, old_ok = F.pad(old, (0, retrieve-fm)), F.pad(old_ok, (0, retrieve-fm))
        ids = torch.cat([recent.clamp_min(0), old], 1)
        fok = torch.cat([recent_ok, old_ok], 1)
        ids = torch.where(fok, ids, 0)
        ages = (t[:, None] - ids).clamp_min(0)
        f = facts.gather(1, ids[..., None].expand(-1, -1, FR.NF)) * fok[..., None]
        lane = b[:, None]
        pos = torch.arange(N, device=DEV)
        win = mem.win[lane, ids]
        hit = win[..., None, :] == pos[:, None]
        has_glimpse = hit.any(-1)
        crop = hit.long().argmax(-1)
        g = mem.g[lane, ids].gather(2, crop[..., None].expand(-1, -1, -1, mem.g.shape[-1])) * has_glimpse[..., None]
        p = mem.tok[lane, ids]
        v = mem.light[lane, ids]
        content = torch.cat([p, g, has_glimpse[..., None].to(p.dtype),
                             F.one_hot(crop, G).to(p.dtype) * has_glimpse[..., None],
                             v[:, :, None].expand(-1, -1, N, -1).to(p.dtype)], -1)
        light = F.pad(v.to(p.dtype), (FR.CONTENT-v.shape[-1], 0))[:, :, None]
        content = torch.cat([content, light], 2)
        world = PL.tables(mem.p)['world'][:N]
        old_mask = mem.wm[lane, ids] | (~world)[None, None]
        old_mask[:, :reserve] = True
        kok = torch.cat([old_mask, torch.ones_like(old_mask[..., :1])], -1) & fok[..., None]
        return {'content':content, 'fth':mem.TH[lane, ids].float(), 'facts':f.float(), 'kok':kok,
                'xq':xq.float(), 'belief':belief.half(), 'frames':ids, 'fok':fok, 'memcell':F.pad(mc,(0,N+1-mc.shape[-1])), 'age':ages}
    return fetch


def extend_pin():
    original = FR.empty_pin
    def empty_pin(shape, k, nw, bd, dev=DEV):
        p = original(shape, k, N+1, bd, dev)
        p['age'] = torch.zeros((*shape, k), dtype=torch.long, device=dev)
        return p
    FR.empty_pin = empty_pin


def install(den, parts):
    """Extend the native reader across the full percept; preserve its place, null and content projections."""
    old_layers = tuple(b.temporal for b in den.blocks)
    for block in den.blocks:
        block.temporal = False
    nh, hd, width = W.RD['heads'], W.RD['head_dim'], 16
    den.history_time = nn.Sequential(nn.Linear(7, 32), nn.SiLU(), nn.Linear(32, nh*(2*hd+1))).to(DEV)
    nn.init.zeros_(den.history_time[-1].weight); nn.init.zeros_(den.history_time[-1].bias)
    world = PL.tables(parts)["world"][:N].clone()
    family = torch.where(world, 0, 1).long()
    family = torch.cat([family, family.new_tensor([2])])
    den.register_buffer('history_family', family, persistent=False)
    den.history_screen = nn.Embedding(N+1, width).to(DEV)
    nn.init.normal_(den.history_screen.weight, std=0.60)
    den.history_kind = nn.Parameter(torch.tensor([[0., -6., -6.], [-4., 1., -1.], [-3., -2., 3.]], device=DEV))

    def pin_for(x):
        pin = den.place_input
        if pin is not None and len(pin['content']) != len(x):
            pin = den.place_sub
        return pin

    def read(tok, pin, indices):
        # SDPA incorporates the native location kernel, relative time, and a learned screen index for non-map fields.
        b,t,k,n = pin['kok'].shape
        nq = indices.shape[-1]
        age = pin['age'].float()
        lag = torch.log1p(age)
        a = torch.stack([lag/8, age.clamp_max(4)/4, *(torch.sin(lag*f) for f in (1.,2.,4.)),
                         torch.cos(lag), torch.cos(lag*2)], -1)
        tm = den.history_time(a).unflatten(-1, (nh, 2*hd+1))
        tk,tv,tb = tm.split((hd,hd,1), -1)
        q = den.mem_q(tok).unflatten(-1, (nh,hd))
        kk,vv = den.mem_kv(pin['content'].to(tok.dtype)).unflatten(-1, (2,nh,hd)).unbind(-3)
        kk = kk + tk[...,None,:,:]; vv = vv+tv[...,None,:,:]
        with torch.autocast(device_type=tok.device.type, enabled=False):
            psi = F.pad(den.mem_psi[:N], (0,0,0,1))
            pq = den.mem_rel(pin['xq'].float()[...,None,:] + psi[indices])
            pk = den.mem_rel(pin['fth'].float()[...,None,:] + psi)
            A, B = den.mem_place.unbind(1)
            cq,sq = pq.cos()[...,None,:],pq.sin()[...,None,:]
            qt = den.history_family[indices]
            Qp = torch.cat([A*cq+B*sq,A*sq-B*cq],-1) * (qt==0)[...,None,None]
            Kp = torch.cat([pk.cos(),pk.sin()],-1) * (den.history_family==0)[...,None]
        screen = den.history_screen.weight
        qs = screen[indices] * (qt==1)[...,None]
        ks = screen * (den.history_family==1)[...,None]
        qkind = den.history_kind[qt]
        kkind = F.one_hot(den.history_family,3).to(qkind.dtype)
        score = den.mem_score(pin['facts'],pin['belief'])
        valid = pin['kok']
        if getattr(den,'history_route','all') != 'all':
            slots = torch.arange(k,device=tok.device)
            if den.history_route == 'old':
                valid = valid & (slots>=RECENT)[None,None,:,None]
            elif den.history_route == 'recent':
                valid = valid & (slots<RECENT)[None,None,:,None]
            elif den.history_route == 'null':
                valid = torch.zeros_like(valid)
        bias = score[...,None,None] + tb.squeeze(-1)[...,None,:] - 1e4*(~valid)[...,None]
        nk,nv = den.mem_null.reshape(2,nh,hd)
        qextra = torch.cat([qs, qkind, torch.ones_like(qkind[...,:1])], -1)
        kextra = torch.cat([ks, kkind], -1).expand(b,t,k,n,-1)
        Q = torch.cat([q/math.sqrt(hd), Qp.to(q.dtype),qextra[...,None,:].expand(-1,-1,-1,nh,-1).to(q.dtype)],-1)
        K = torch.cat([kk, Kp[...,None,:].expand(-1,-1,-1,-1,nh,-1).to(kk.dtype),
                       kextra[...,None,:].expand(-1,-1,-1,-1,nh,-1).to(kk.dtype),bias[...,None].to(kk.dtype)],-1)
        E = Q.shape[-1]
        # granularity.py (Claude, 11-27): which frames each query may read, from the query's own affinity without the bias
        # column (frame score + age bias, which also set the level against the null); the read itself is unchanged.
        route = getattr(den, 'history_routing', None)
        if 'allow' in pin:
            allow = pin['allow']
        elif route is None:
            allow = None
        elif getattr(route, 'with_frame_score', False):
            allow = route(Q, K, valid, nk, score)
        elif getattr(route, 'with_read_logits', False):
            allow = route(Q, K, valid, nk)
        else:
            allow = route(Q[..., :-1], K[..., :-1], valid)
        token_allow = None
        if isinstance(allow, tuple):
            allow, token_allow = allow
        pad = (-E)%8
        Q = F.pad(Q,pad=(0,pad)).flatten(0,1).transpose(1,2).contiguous()
        K = F.pad(K,pad=(0,pad)).flatten(2,3).flatten(0,1).transpose(1,2)
        K = torch.cat([K,F.pad(nk.to(K.dtype),(0,E+pad-hd))[None,:,None].expand(b*t,-1,-1,-1)], 2).contiguous()
        V = torch.cat([vv.flatten(2,3).flatten(0,1).transpose(1,2),nv.to(vv.dtype)[None,:,None].expand(b*t,-1,-1,-1)],2).contiguous()
        trace = getattr(den, 'history_trace', None)
        if trace is not None:
            last = torch.arange(t-1,b*t,t,device=tok.device)
            with torch.autocast(device_type=tok.device.type, enabled=False):
                logits = Q[last].float() @ K[last].transpose(-1,-2).float()
                att = logits.softmax(dim=-1).mean(1)
            trace['mass'] = att[..., :-1].unflatten(-1,(k,n)).sum(-1).cpu()
            trace['null'] = att[..., -1].cpu()
        mask = None
        if allow is not None:                                            # [bt, 1, nq, k n + 1]; the null is always readable
            visible = (allow.flatten(0,1).repeat_interleave(n,-1) if token_allow is None
                       else token_allow.flatten(0,1).flatten(-2))
            mask = torch.cat([visible, allow.new_ones(b*t,nq,1)], -1)[:, None]
            diag = getattr(den, 'history_gran_diag', None)
            if diag is not None:
                with torch.autocast(device_type=tok.device.type, enabled=False):
                    diag['null'] = torch.stack([(Q[:,h:h+1].float() @ K[:,h:h+1].float().transpose(-1,-2)).masked_fill(~mask,-torch.inf)
                                                .softmax(-1)[:,0,:,-1] for h in range(nh)], 1).mean(1).cpu()   # [bt, nq]
        with W.SDPA_KERNELS():
            o = F.scaled_dot_product_attention(Q,K,V,attn_mask=mask,scale=1.)
        return den.mem_out(o.transpose(1,2).reshape(b,t,nq,-1).to(tok.dtype)).to(tok.dtype)

    def decorate(tok, idx):
        pin = pin_for(tok)
        if pin is None:
            return tok
        values = []
        for a in range(0,tok.shape[1],24):
            pp = {k:v[:,a:a+24] for k,v in pin.items()}
            x, i = tok[:,a:a+24], idx[:,a:a+24]
            if getattr(den, 'history_expand', None) is not None:      # routed.py: route, then gather the picked frames
                pp = den.history_expand(x, pp, i)
            values.append(checkpoint(read,x,pp,i,use_reentrant=False) if torch.is_grad_enabled() else read(x,pp,i))
        return tok + torch.cat(values,1)

    def embed(x, memory, fix):
        tok,ang = M.Denoiser.embed(den,x,memory,fix)
        bt = tok.shape[:2]
        idx = torch.cat([torch.arange(N,device=tok.device).expand(*bt,-1),M.window(fix),
                         torch.full((*bt,1),LIGHT,dtype=torch.long,device=tok.device)],-1)
        # The record and belief tokens are still distinct inputs. Only sensory queries read observations.
        z = decorate(tok[:,:,:N+G+1],idx)
        return torch.cat([z,tok[:,:,N+G+1:]],2),ang
    den.embed = embed

    def spatial_stack(tok,c,ang,keep=None):
        for was_temporal,block in zip(old_layers,den.blocks):
            phase = torch.zeros_like(ang) if was_temporal else ang
            if den.checkpoint and den.training and keep is None:
                tok = checkpoint(lambda z, layer=block, p=phase: layer(z,c,p,None,None,den.phys)[0],tok,use_reentrant=False)
                kv = None
            else:
                tok,kv = block(tok,c,phase,None,None,den.phys)
            if keep is not None:
                keep.append(kv)
        return tok

    def forward(x, code, pa, memory, fix, episode, valid):
        tok,ang = embed(x,memory,fix)
        c = den.conds(code,pa)
        return den.head(spatial_stack(tok,c,ang),c)

    def step(x, code, pa, memory, fix, cache, keep=None):
        tok,ang = embed(x,memory,fix)
        c = den.conds(code,pa)
        return den.head(spatial_stack(tok,c,ang,keep),c), []

    def glimpse_step(g, code, pa, fix, cache, kept):
        cells = M.window(fix)
        tok = decorate(den.inp[1](g) + den.pos[cells] + den.kind[1],cells)
        ang = torch.cat([(cells%M.GRID)[...,None]*den.f_space,(cells//M.GRID)[...,None]*den.f_space],-1)
        c = den.cond(code,pa)
        for was_temporal,block,kv in zip(old_layers,den.blocks,kept):
            tok = block(tok,c,torch.zeros_like(ang) if was_temporal else ang,pkv=kv)[0]
        shift,scale = den.final_mod(F.silu(c)).unsqueeze(2).chunk(2,-1)
        return den.out[1](den.final_norm(tok)*(1+scale)+shift)
    den.forward, den.step, den.glimpse_step = forward, step, glimpse_step
    den.new_cache = lambda: None
    den.commit = lambda cache, new: None


def load(arm='c',path=None):
    torch.manual_seed(61129)
    model,cfg,parts = U.load('native')
    if arm=='c':
        install(model.denoiser, parts)
        extend_pin()
    model.eval()
    if path is not None:
        state=torch.load(path,map_location=DEV,weights_only=False)
        model.denoiser.load_state_dict(state['read'])
        if 'belief' in state:
            model.belief.load_state_dict(state['belief'])
    return model,cfg,parts


def train(updates,cap,focus='base',resume=None,reserve=RECENT,total=RECENT+OLD):
    """Use the same Stage B data and ordinary shortcut objective; keep the state networks fixed in the first pilot."""
    torch.manual_seed(61129)
    output=OUT if focus=='base' else OUT/focus
    output.mkdir(parents=True,exist_ok=True)
    t0=time.monotonic()
    model,cfg,parts = load(path=resume)
    den=model.denoiser
    ck = torch.load(S2.P15,map_location=DEV,weights_only=False)
    d,p=cfg['data'],cfg['data']['context_prefix']
    old,new=[],[]
    for name,prm in den.named_parameters():
        if name.startswith('mem_score.'):
            continue
        prm.requires_grad_(True)
        (new if name.startswith('history_') else old).append(prm)
    state_weights=[]
    if focus!='base':
        for name,prm in model.belief.named_parameters():
            if focus=='plastic_mamba' or name.startswith('memory_out.'):
                prm.requires_grad_(True)
                state_weights.append(prm)
    groups_opt=[{'params':old,'lr':1e-5},{'params':new,'lr':2e-4}]
    if state_weights:
        groups_opt.append({'params':state_weights,'lr':3e-5})
    opt=torch.optim.AdamW(groups_opt,betas=tuple(cfg['optimizer']['betas']),eps=cfg['optimizer']['eps'],weight_decay=.01)
    split=D.load_split(cfg)['train']
    seeds={'long_c':2026112710,'unreserved':2026112711,'low_budget':2026112712,'reserved_control':2026112711}   # the control replays unreserved's stream
    seed=ck['world_seed'] if focus=='base' else seeds.get(focus,2026112709)
    streams=PR.PosStreams(split,d['streams'],p,seed=seed,targets_offsets=D.frame_offsets(split))
    if focus=='base':
        streams.load_state(ck['streams'])
        carry,belief_prefix,record=ck['carry'],ck['cache'].to(DEV),ck['record'].to(DEV)
    else:
        carry=model.belief.initial(d['streams'],DEV)
        belief_prefix=torch.zeros_like(ck['cache'],device=DEV)
        record=model.record.zero(d['streams'],DEV)
    sp,starts=PR.label_positions(split)
    base=ck['state']['update']
    del ck
    sb=FR.ChunkMemory(parts,d['streams'],split,sp,starts,W.belief_dim(cfg))
    sb.K=total; sb.cache=FR.empty_pin((d['streams'],16),sb.K,N+1,sb.Bd)
    sb.mem.fetch=fetcher(sb.mem,reserve,total=total)
    model.gaze_forecast=None; model.train(); den.checkpoint=False
    groups=np.array_split(np.arange(d['streams']),8)
    gen=torch.Generator(device=DEV)
    stats=[]
    def save_weights(name,u):
        state={'read':den.state_dict(),'step':u,'reserved_frames':reserve,'total_frames':total,'stream_seed':seed}
        if state_weights:
            state['belief']=model.belief.state_dict()
        torch.save(state,output/name)
    for u in range(1,updates+1):
        if time.monotonic()-t0>cap: break
        chunk=streams.next(64)
        with torch.no_grad(),TR.autocast(DEV,cfg):
            pc=model.perception(torch.as_tensor(chunk['frames'],device=DEV),torch.as_tensor(chunk['fixation'],device=DEV))
        bel=W.beliefs(model,chunk,carry,belief_prefix,record,cfg,np.array_split(np.arange(d['streams']),W.BELIEF_GROUPS),pc)
        gen.manual_seed(SB['explore_seed']+base+u)
        pin,mot=sb.feats(chunk,pc,bel,den.mem_score,gen,k=sb.K,explore=0)
        del pc,bel
        if u==1:
            age,ok,idx=pin['age'],pin['fok'],pin['frames']
            lags=torch.arange(1,reserve+1,device=DEV)
            expected=torch.as_tensor(chunk['valid'],device=DEV)[...,None]&(torch.as_tensor(chunk['ts'],device=DEV)[...,None]>=lags)
            assert torch.equal(ok[:,p:,:reserve],expected[:,p:])
            have_recent=ok[...,:reserve]
            assert (age[...,:reserve][have_recent]==lags.expand_as(expected)[have_recent]).all()
            assert (age[...,reserve:][ok[...,reserve:]]>reserve).all()
            duplicates=(idx[...,None]==idx[...,None,:])&ok[...,None]&ok[...,None,:]
            assert not duplicates.triu(1).any()
            assert den.new_cache() is None and not any(b.temporal for b in den.blocks)
            print(f'causal IDs, {reserve} reserved of {total}, donor deduplication and no temporal layers/cache: pass',flush=True)
        boot=TR.bootstrap_rows(cfg,seed,base+u)
        opt.zero_grad(set_to_none=True)
        losses=[]
        for rows in groups:
            den.place_input=W.select(pin,torch.as_tensor(rows,device=DEV)); den.motion_input=mot[rows]
            terms,co,be,re=TR.p1_losses(model,D.select(chunk,rows),M.carry_rows(carry,rows),belief_prefix[rows],None,cfg,boot[rows],base+u,None,record[rows],None)
            (terms['g1']/len(groups)).backward()
            M.carry_put(carry,rows,co); belief_prefix[rows]=be; record[rows]=re
            losses.append(terms['g1'].detach())
        if u==1 and state_weights:
            direct=[p for name,p in model.belief.named_parameters() if p.requires_grad and not name.startswith('memory_out.')]
            recurrent_grad=sum(float(p.grad.detach().float().square().sum()) for p in direct if p.grad is not None)**.5
            out_grad=sum(float(p.grad.detach().float().square().sum()) for p in model.belief.memory_out.parameters() if p.grad is not None)**.5
            assert out_grad>0 and (recurrent_grad>0)==(focus=='plastic_mamba')
            print('belief projection grad',out_grad,'belief upstream grad',recurrent_grad,flush=True)
        norm=torch.nn.utils.clip_grad_norm_(old+new+state_weights,1.0,error_if_nonfinite=True)
        opt.step(); den.place_input=den.place_sub=None
        stats.append({'step':u,'g1':float(torch.stack(losses).mean()),'grad_norm':float(norm),'seconds':time.monotonic()-t0})
        if u==1 or u%10==0 or u==updates:
            print(json.dumps(stats[-1]),'peak GiB',torch.cuda.max_memory_allocated()/2**30,flush=True)
            (output/'train.json').write_text(json.dumps(stats,indent=2)+'\n')
        if u in {1,30,60,120,180,updates//2,updates}:
            save_weights(f'c_{u}.pt',u)
    if stats:
        (output/'train.json').write_text(json.dumps(stats,indent=2)+'\n')
        save_weights('latest.pt',stats[-1]['step'])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--updates',type=int,default=120)
    p.add_argument('--cap',type=int,default=520)
    p.add_argument('--focus',choices=['base','plastic_mamba','fixed_mamba','long_c','unreserved','low_budget','reserved_control'],default='base')
    p.add_argument('--resume',type=Path)
    p.add_argument('--reserve',type=int,choices=range(RECENT+1),default=RECENT)
    p.add_argument('--frames',type=int,choices=[4,6,8],default=RECENT+OLD)
    a=p.parse_args()
    if (a.focus=='base') != (a.resume is None):
        p.error('continued arms use a shared C warm-start checkpoint')
    train(a.updates,a.cap,a.focus,a.resume,a.reserve,a.frames)
