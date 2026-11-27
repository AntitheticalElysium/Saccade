"""Matched DEV and state-path interventions for the cache-free pilot."""
import argparse
import inspect
import json
from pathlib import Path

import numpy as np
import torch

from . import cache_free as C
from .cache_free import PA,W,FR,PR,D,M,DEV
KINDS = ('previous','recent_return','archived_return','new','hud','glimpse','lighting','full','previous_still','previous_moved')


def parts_from_dev(episodes):
    with np.load(W.S.LABELS / 's0_dev_labels.npz') as a:
        starts = np.r_[0, np.cumsum(a['ep_T'] + 1)]
        keys = {(int(sh), int(sl)): i for i, (sh, sl) in enumerate(zip(a['ep_shard'], a['ep_slot']))}
        rows = [keys[(e.shard, e.slot)] for e in episodes]
        assert all(int(a['ep_T'][row]) == e.T for row, e in zip(rows, episodes))
        return a['s_pos'].astype(np.int64), starts[rows]


def install_loader(arm, weights):
    original = W.load_world
    def load(update):
        W.load_world = original
        try:
            return C.load(arm, weights)
        finally:
            W.load_world = load
    W.load_world = load


def fixed_fetch(mem, side, arm, reserve=4, strategy="entering", budget_probe=False,total=8):
    fetch_original = C.fetcher(mem, reserve, strategy,total) if arm=='c' else C.U.candidates(mem)
    @torch.no_grad()
    def fetch(score,b,t,xq,belief,k,explore=0,gen=None,unc_now=None):
        p = fetch_original(score,b,t,xq,belief,k,explore,gen,unc_now)
        cov,_ = PA.SD.cover_of(mem,b,t,xq,max(int(t.max()),1))
        kind,age = PA.SD.kinds_of(cov,t)
        cut = (0 if budget_probe else reserve) if arm=='c' else 0
        ids,ok = p['frames'][:,cut:],p['fok'][:,cut:]
        shown = (cov.gather(1,ids[...,None].expand(-1,-1,cov.shape[-1])) & ok[...,None]).any(1)
        archive_kind = (kind==1)&(age>4)
        rows = torch.stack([kind==0, (kind==1)&(age<=4), archive_kind if budget_probe else archive_kind&shown, kind==2],1).cpu()
        cover=shown.cpu() if budget_probe else None
        for i,(lane,ts) in enumerate(zip(b.tolist(),t.tolist())):
            side[(lane,ts)] = rows[i]
            if cover is not None:
                side[('coverage',lane,ts)] = cover[i]
        return p
    return fetch


def foreign_rows(episodes):
    diff = episodes[:,None] != episodes[None,:]
    n = len(episodes)
    idx = torch.arange(n,device=DEV)
    rank = ((idx[None,:]-idx[:,None]) % n).masked_fill(~diff,n)
    return rank.argmin(1), diff.any(1)


def interventions(mem, swap, mode):
    belief, record = mem
    def replace(v):
        return torch.cat([v[:,:-1],v[swap,-1:]],1)
    if mode in ('mamba','states','states_no_recent'):
        belief = replace(belief)
    if mode in ('record','states','states_no_recent'):
        record = replace(record)
    return belief,record


def parity(den,x,code,pa,mem,fix,ep,va,pin,mot):
    """Direct streaming path versus the same chunk, and poison an independent target's current payload."""
    def head(v): return v[:1,-1:]
    x_=tuple(head(v) for v in x)
    c_=tuple(head(v) for v in code)
    m_=tuple(head(v) for v in mem)
    p_={k:head(v) for k,v in pin.items()}
    pa_,fx_,ep_,va_,mot_=(head(v) for v in (pa,fix,ep,va,mot))
    den.place_input,den.motion_input=p_,mot_
    with torch.autocast('cuda',enabled=False):
        out, new = den.step(tuple(v.float() for v in x_),c_,pa_,tuple(v.float() for v in m_),fx_,den.new_cache())
        bat=den(tuple(v.float() for v in x_),c_,pa_,tuple(v.float() for v in m_),fx_,ep_,va_)
        assert den.new_cache() is None and new==[]
        err=max(float((a-b).abs().max()) for a,b in zip(out,bat))
        assert err < 1e-6, err
        first_half = x[0].shape[1]-2
        before = tuple(v[:1].float().clone() for v in x)
        after = tuple(v.clone() for v in before)
        after[0][:,first_half:] += 5
        den.place_input={k:v[:1] for k,v in pin.items()}; den.motion_input=mot[:1]
        f=lambda z:den(z,tuple(v[:1] for v in code),pa[:1],tuple(v[:1].float() for v in mem),fix[:1],ep[:1],va[:1])
        a,b=f(before),f(after)
        poison=max(float((u[:,:first_half]-v[:,:first_half]).abs().max()) for u,v in zip(a,b))
        assert poison == 0, poison
        # Also check the two-stage glimpse sampler against the full same-frame path.
        kept=[]
        den.place_input,den.motion_input=p_,mot_
        physical,_=den.step(tuple(v.float() for v in x_),c_,pa_,tuple(v.float() for v in m_),fx_,None,keep=kept)
        fine=den.glimpse_step(x_[1].float(),c_[1],pa_,fx_,None,kept)
        fine_err=float((physical[1]-fine).abs().max())
        assert fine_err < 2e-5,fine_err
    return {'streaming_chunk_max_abs':err,'future_noisy_payload_max_abs':poison,'glimpse_cascade_max_abs':fine_err}


def audit(arm,weights,label,chunks=6,only_intact=False,challenge_mamba=False,reserve=None,strategy="entering",total=8):
    install_loader(arm,weights)
    recent_options=('no_recent','states_no_recent','reverse_recent_age','no_history') if arm=='c' else ('no_window',)
    arms=('intact',) if only_intact else ('intact','record','mamba','states',*recent_options)
    if challenge_mamba:
        arms=('intact','mamba','stale_mamba','no_recent')
    if reserve is not None:
        assert arm=='c'
        arms=('intact',)
    ns=vars(PA).copy()
    ns.update(PARTS=parts_from_dev,fixed_fetch=fixed_fetch,interventions=interventions,foreign_rows=foreign_rows,
              parity=parity,CHECK={},ARM=arm,ARMS=arms,CHUNKS=chunks,WARM=2,KINDS=KINDS,
              BUDGET=reserve is not None,RESERVE=4 if reserve is None else reserve,STRATEGY=strategy,TOTAL=total,C_N=C.N,C_G=C.G)
    src=inspect.getsource(PA.main)
    a=src.index('    streams = PR.PosStreams'); b=src.index('    ramp =',a)
    src=src[:a]+'''    episodes = [e for e in split['dev'] if e.T >= 256]
    episodes = [episodes[i] for i in np.random.default_rng(66211).choice(len(episodes),size=48,replace=False)]
    streams = PR.PosStreams(episodes,d['streams'],P,seed=66211,targets_offsets=D.frame_offsets(episodes))
    spos,start = PARTS(episodes)
    carry = model.belief.initial(d['streams'],DEV)
    cache = torch.zeros_like(ck['cache'],device=DEV)
    record = model.record.zero(d['streams'],DEV)
    sb = FR.ChunkMemory(parts,d['streams'],episodes,spos,start,Bd)
    sb.K = K_ = TOTAL if ARM=='c' else 4
    sb.cache = FR.empty_pin((d['streams'],16),K_,nW,Bd)
    side={}
    sb.mem.fetch=fixed_fetch(sb.mem,side,ARM,RESERVE,STRATEGY,BUDGET,TOTAL)
    if ARM=='native':
        win_fn=den._window
        def window(T,episode,valid,device):
            (idx,allowed),ang=win_fn(T,episode,valid,device)
            if getattr(den,'pilot_no_window',False):
                allowed=allowed.clone(); allowed[:,-1,:-1]=False
            return (idx,allowed),ang
        den._window=window
'''+src[b:]
    a=src.index('    def forward('); b=src.index('    def audit_subset(',a)
    src=src[:a]+'''    def forward(xw,noise,s,pin,aux,mode,swap):
        pa,mem_,fx,ep,va,mot=aux
        n=xw[0].shape[0]
        sig=torch.full((n,P+1),sc['context_signal'],device=DEV,dtype=torch.long); sig[:,-1]=s
        frac=sig.float()/k
        bc=lambda z,y:z.reshape(*z.shape,*[1]*(y.ndim-2))
        zn=tuple((1-bc(frac,a))*v+bc(frac,a)*a for a,v in zip(xw,noise))
        code=M.shortcut_code(sig,torch.full_like(sig,step),k)
        code=(code,code)
        if ARM=='c' and not CHECK:
            CHECK.update(parity(den,zn,code,pa,mem_,fx,ep,va,pin,mot))
            print('causal/streaming',CHECK,flush=True)
        if mode=='reverse_recent_age':
            pin=dict(pin)
            age=pin['age'].clone()
            ok=pin['fok'][:,-1,:4].all(-1)
            age[ok,-1,:4]=age[ok,-1,:4].flip(-1)
            pin['age']=age
        den.place_input=pin;den.motion_input=mot
        den.history_route='null' if mode=='no_history' else ('old' if mode in ('no_recent','states_no_recent') else 'all')
        den.pilot_no_window=mode=='no_window'
        mi=interventions(mem_,swap,mode)
        if mode=='stale_mamba':
            b_,r=mi
            local=(ep[:,-1]==ep[:,-2]) & va[:,-2]
            stale=torch.where(local.reshape(-1,*([1]*(b_.ndim-2))), b_[:,-2], b_[:,-1])
            mi=(torch.cat([b_[:,:-1],stale[:,None]],1),r)
        den.history_trace={} if BUDGET and s==0 else None
        with TR.autocast(DEV,cfg):
            out=den(zn,code,pa,mi,fx,ep,va)
        trace=den.history_trace
        den.history_trace=None
        den.history_route='all';den.pilot_no_window=False
        err=tuple((o[:,-1].float()-z[:,-1].float()).square() for o,z in zip(out,xw))
        return err[0].sum(-1).cpu(),err[1].sum((1,2)).cpu(),err[2].sum(-1).cpu(),trace

'''+src[b:]
    a=src.index('        moved = (mot.abs()');b=src.index('        for s in LEVELS:',a)
    src=src[:a]+'''        eps=AUD['epids'][b_.cpu().numpy(),t_.cpu().numpy()]
        times=AUD['ts'][b_.cpu().numpy(),t_.cpu().numpy()]
        swap,having=foreign_rows(torch.as_tensor(eps,device=DEV))
        masks=dict(zip(KINDS[:4],kinds.unbind(1)))
        move=(mot[:,-1].abs().sum(-1)>0).cpu()
        masks.update(previous_still=masks['previous'] & ~move[:,None], previous_moved=masks['previous'] & move[:,None])
        res={'n':n,'ep':eps,'time':times,'different':having.cpu().numpy(),'counts':{key:m.sum(-1).numpy() for key,m in masks.items()}}
        if BUDGET:
            age=q['age'][:,-1].cpu()
            fok=q['fok'][:,-1].cpu()
            covered=torch.stack([side[('coverage',int(AUD['rows'][int(b)]),int(ts[int(b),int(t)]))] for b,t in choices])
            res['diag']={'ages':age.numpy(), 'valid':fok.numpy(), 'has_latest':((age==1)&fok).any(1).numpy()}
            for key,m in masks.items():
                res['diag']['shown_'+key]=(covered&m).sum(-1).numpy()
        if ARM=='native':
            modes=cfg['record']['modes']
            channels=xw[0].shape[-1]
            half=channels*modes
            r=mem_[1][:,-1,:,:2*half].float()
            re,im=r.split(half,-1)
            r=torch.cat([v.unflatten(-1,(channels,modes)) for v in (re,im)],-1)
            res['trace']={'record':r.half().cpu().numpy(), 'belief':mem_[0][:,-1].float().flatten(1).half().cpu().numpy(),
                          'previous_p':xw[0][:,-5:-1].flip(1).half().cpu().numpy(),
                          'previous_v':xw[2][:,-2].float().cpu().numpy(),
                          'same_episode':(aux[3][:,-5:]==aux[3][:,-1:]).all(1).cpu().numpy()}
'''+src[b:]
    a=src.index('            errs = {}',a);b=src.index('        rows_out.append(res)',a)
    src=src[:a]+'''            errs={}
            for mode in ARMS:
                with torch.no_grad():
                    p,g,v,trace=forward(xw,noise,s,q,aux,mode,swap)
                if trace is not None:
                    mass=trace['mass']
                    null=trace['null']
                    age=q['age'][:,-1].cpu()
                    rct=(age<=4)[:,None,:]
                    v0=(mass*rct).sum(-1)
                    v1=(mass*~rct).sum(-1)
                    wa=(mass*age[:,None]).sum(-1)
                    fields={'recent_mass':v0,'old_mass':v1,'age_mass':wa,'null':null}
                    for key,m in masks.items():
                        for field,val in fields.items():
                            res['diag'][key+'_'+field]=(val[:,cells.cpu()]*m).sum(-1).numpy()
                    for key,start,end in (('hud',MAP,C_N),('glimpse',C_N,C_N+C_G),('lighting',C_N+C_G,C_N+C_G+1)):
                        for field,val in fields.items():
                            res['diag'][key+'_'+field]=val[:,start:end].sum(-1).numpy()
                r={key:(p[:,cells.cpu()]*m).sum(-1).numpy() for key,m in masks.items()}
                r.update(hud=p[:,MAP:].sum(-1).numpy(),glimpse=g.numpy(),lighting=v.numpy(),full=(p.sum(-1)+g+v).numpy())
                errs[mode]=r
            res[s]={'errs':errs,'ramp':ramp[s]}
'''+src[b:]
    src=src.replace('den.mem_score, gen, k=16, explore=0)','den.mem_score, gen, k=K_, explore=0)')
    # The cold store and the preceding checkpoint must evaluate identical request IDs even at episode starts.
    src=src.replace('pin["fok"].all(-1) & valid', 'valid')
    def save(rows,world):
        out={k:np.concatenate([r[k] for r in rows]) for k in ('ep','time','different')}
        for kind in (*KINDS[:4], 'previous_still','previous_moved'): out['count_'+kind]=np.concatenate([r['counts'][kind] for r in rows])
        for mode in arms:
            for kind in KINDS:
                out[f'{mode}/{kind}']=np.concatenate([sum(r[s]['ramp']*r[s]['errs'][mode][kind] for s in PA.LEVELS) for r in rows])
                out[f'{mode}/s0_{kind}']=np.concatenate([r[0]['errs'][mode][kind] for r in rows])
        if reserve is not None:
            for key in rows[0]['diag']:
                out[key]=np.concatenate([r['diag'][key] for r in rows])
        np.savez(C.OUT/f'{label}.npz',**out)
        if arm=='native':
            trace={key:np.concatenate([r['trace'][key] for r in rows]) for key in rows[0]['trace']}
            np.savez(C.OUT/'state_probe_bank.npz',ep=out['ep'],**trace)
        (C.OUT/f'{label}_checks.json').write_text(json.dumps(ns['CHECK'],indent=2)+'\n')
        print('saved',label,len(out['ep']),len(np.unique(out['ep'])),flush=True)
    ns['summarise']=save
    exec(compile(src,PA.__file__,'exec'),ns)
    ns['main']('split')


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('arm',choices=['c','native']);ap.add_argument('label');ap.add_argument('--weights',type=Path)
    ap.add_argument('--chunks',type=int,default=6)
    ap.add_argument('--only-intact',action='store_true')
    ap.add_argument('--challenge-mamba',action='store_true')
    ap.add_argument('--reserve',type=int,choices=[0,2,4])
    ap.add_argument('--rank',choices=['entering','learned'],default='entering')
    ap.add_argument('--frames',type=int,choices=[4,6,8],default=8)
    args=ap.parse_args();audit(args.arm,args.weights,args.label,args.chunks,args.only_intact,args.challenge_mamba,args.reserve,args.rank,args.frames)
