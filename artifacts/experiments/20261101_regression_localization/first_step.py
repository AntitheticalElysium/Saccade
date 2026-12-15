"""FIRST_STEP_PLAN.md: same native conditioning, training-type versus terminal-prior input."""
import os
os.environ.setdefault('JAX_PLATFORMS','cpu')
import importlib,json,math
from pathlib import Path
import numpy as np
import torch
from saccade import model as M,train as TR
from saccade.eval import s1 as S

T=importlib.import_module('artifacts.experiments.20261101_regression_localization.trace')
F=importlib.import_module('artifacts.experiments.20261101_regression_localization.field')
HERE=Path(__file__).resolve().parent
DEV=torch.device('cuda')


@torch.no_grad()
def run(model,cfg,enc,rows,w,b):
    gen=torch.Generator(device=DEV).manual_seed(611151);out={}
    score=lambda x:(F.features(tuple(z[:,0] for z in x))@w+b).float().cpu().numpy()
    s=cfg['edm']['sampler'];sig=s['sigma_max']*(1+min(s['s_churn']/s['steps'],math.sqrt(2)-1))
    for i in range(0,len(rows),32):
        br=[r for r in rows[i:i+32] for _ in range(4)]
        take=lambda k,dt:torch.stack([enc[e][k][t+dt] for e,t in br]).to(DEV)
        add=lambda k,x:out.setdefault(k,[]).append(x)
        with TR.autocast(DEV,cfg):
            cache=model.denoiser.new_cache()
            for dt in range(-8,0):
                x=tuple(take(k,dt).float()[:,None] for k in ('p','g','v'))
                cache=M.context_pass(model.denoiser,x,take('prev_action',dt)[:,None],model.belief.memory(take('bp',dt).float())[:,None],take('fix',dt)[:,None],cache,cfg,gen)
            target=tuple(take(k,0).float()[:,None] for k in ('p','g','v'))
            noise=tuple(sig*torch.randn(x.shape,device=DEV,generator=gen) for x in target)
            mem=model.belief.memory(take('bp',0).float())[:,None];fix=take('fix',0)[:,None];act=take('prev_action',0)[:,None]
            prev=take('p',-1).float()[:,:63].flatten(1);direction=prev/prev.norm(dim=-1,keepdim=True)
            cs,co,ci,cn=M.precondition(torch.full((len(br),1),sig,device=DEV),cfg['edm']['sigma_data'])
            for name,x in [('real_noised',tuple(y+n for y,n in zip(target,noise))),('pure',noise)]:
                raw,_=model.denoiser.step(tuple(M._bcast(ci,z)*z for z in x),cn,act,mem,fix,cache)
                clean=tuple(M._bcast(cs,z)*z+M._bcast(co,z)*r.float() for z,r in zip(x,raw))
                add(name+'_raw',score(clean));add(name+'_clamp',score(tuple(z.clamp(-3,3) for z in clean)))
                add(name+'_input_along_previous',((x[0][:,0,:63].flatten(1)*direction).sum(-1)).float().cpu().numpy())
            add('prior_mean_shift_in_noise_sd',((target[0][:,0,:63].flatten(1)*direction).sum(-1)/sig).float().cpu().numpy())
            add('real',score(target));add('ep',np.array([e for e,t in br]));add('t',np.array([t for e,t in br]))
    return {k:np.concatenate(v) for k,v in out.items()},sig


def main():
    torch.set_num_threads(4);outdir=HERE/'first_step';outdir.mkdir(exist_ok=True)
    rr={c:[tuple(x) for x in v] for c,v in json.loads((HERE/'field/contexts.json').read_text()).items()}
    field=json.loads((HERE/'field/summary.json').read_text())
    L=S.first_episodes(dict(np.load(S.LABELS/'s0_dev_labels.npz')),200)
    rules={int(k):tuple(v) for k,v in json.loads((T.PM.HERE/'map.json').read_text())['rule'].items()}
    res={'plan_sha256':TR.file_sha256(HERE/'FIRST_STEP_PLAN.md'),'models':{}}
    for world in ('p1f','beta'):
        model,cfg=T.AI.load(T.WORLDS[world]/'ckpt_10.pt');model.requires_grad_(False)
        fit=field['models'][world]['reader'];w=torch.tensor(fit['weights'],device=DEV,dtype=torch.float32);b=fit['bias']
        res['models'][world]={}
        for policy in ('random','guided'):
            enc=S.encode(model,L,cfg,windows=T.PM.window_of_state(L,rules) if policy=='guided' else None)
            res['models'][world][policy]={}
            for cl,rows in rr.items():
                raw,sig=run(model,cfg,enc,rows,w,b);np.savez_compressed(outdir/f'{world}_{policy}_{cl}.npz',**raw)
                z={k:F.AN.estimate(v,raw['ep']) for k,v in raw.items() if k not in ('ep','t')}
                z['paired_input_effect']=F.AN.estimate(raw['pure_raw']-raw['real_noised_raw'],raw['ep']);z['sigma_hat']=sig
                res['models'][world][policy][cl]=z
                print(world,policy,cl,{k:round(z[k]['mean'],3) for k in ('real','real_noised_raw','pure_raw','prior_mean_shift_in_noise_sd')},flush=True)
            (outdir/'summary.json').write_text(json.dumps(res,indent=1))
            del enc
        del model;torch.cuda.empty_cache()
    print('DONE',outdir,flush=True)


if __name__=='__main__':main()
