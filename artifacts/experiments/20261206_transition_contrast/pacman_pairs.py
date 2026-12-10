"""Action and real-history effect maps on frozen Pac-Man v2, CPU only."""
import importlib
import json
from pathlib import Path

import numpy as np
import torch

from saccade import data as D, model as M
from artifacts.pacman_display.world import load_world

HERE=Path(__file__).resolve().parent
EXP=HERE.parent
SOURCE=importlib.import_module('artifacts.experiments.20261206_pacman_failure_localization.frozen_probes')
MAP=importlib.import_module('artifacts.experiments.20261206_steering_decision.caer_map')
CPU=torch.device('cpu')


def pairs(episodes):
    previous=SOURCE.HERE/'run'
    clocks=json.loads((previous/'frozen_probes.json').read_text())['clock']['roots']
    terminals=json.loads((previous/'events_visible.json').read_text())['terminal']['roots']
    rows={}
    turn=json.loads(SOURCE.F.FIRST.PANEL.read_text())['trials']
    rows['turn']=[dict(episode=turn[i]['source_index'],key=turn[i]['key'],prior=[turn[i]['frame']]*2,length=48,
                       action=[turn[i]['branches'][tag]['keys'][0] for tag in ('straight','turn')],
                       endpoints=[MAP.frame(turn[i]['branches'][tag]) for tag in ('straight','turn')])
                  for i in np.random.default_rng(30361).permutation(len(turn))[:24]]
    for name,earlier,candidates in (('ready',8,clocks),('terminal',4,terminals)):
        result=[]
        for i,t in candidates:
            e=episodes[i]
            a=D.episode_fields(e)['actions_taken']
            if a[t-1]!=a[t-earlier-1]:continue
            before=[t-earlier,t]
            result.append(dict(episode=i,key=e.key,prior=before,length=96,action=[int(a[t-1])]*2,
                               endpoints=[D.frames_of(e,j,j)[0] for j in before]))
        rows[name]=result[:24]
    return rows


def vector_metrics(actual, difference):
    strength=actual.norm(dim=-1)
    supported=strength>=.25*strength.amax(dim=-1,keepdim=True)
    projected=((actual*difference).sum(-1)*supported).sum(-1)/((strength.square()*supported).sum(-1)).clamp_min(1e-8)
    dev=((difference-actual).square().sum(-1)*supported).sum(-1).sqrt()/((strength.square()*supported).sum(-1).sqrt()).clamp_min(1e-8)
    motion=difference.norm(dim=-1)
    mass=(motion*supported).sum(-1)/motion.sum(-1).clamp_min(1e-8)
    return {'area':supported.float().mean(-1).tolist(),'mass':mass.tolist(),'projection':projected.tolist(),
            'contrast_error':dev.tolist(),'total_effect':motion.sum(-1).tolist()}


@torch.inference_mode()
def measure(model,cfg,episodes,cohort,rows):
    den=model.denoiser
    stem=[];target=[];result=[]
    for j in range(0,len(rows),8):
        part=rows[j:j+8]; size=len(part)
        origins=[(r['episode'],r['prior'][b],r['length']) for b in (0,1) for r in part]
        snaps=[SOURCE.SHORT.warm_short(model,cfg,episodes,i,t,n) for i,t,n in origins]
        cache,_,belief,record,_,d=SOURCE.F.FIRST.P.stack_snaps(snaps)
        frames=torch.from_numpy(np.stack([r['endpoints'][b] for b in (0,1) for r in part]))
        p,v=model.perception.periphery(frames)
        y=p.reshape(2,size,81,-1)
        action=torch.tensor([r['action'][b] for b in (0,1) for r in part])[:,None]
        fix=torch.ones(2*size,1,2,dtype=torch.long)
        rng=torch.Generator().manual_seed(30362+j)
        noise=lambda shape:torch.randn((size,1,*shape),generator=rng).repeat(2,*([1]*(1+len(shape))))
        zp,zv=noise(d[0]),noise(d[2]);g=torch.zeros(2*size,1,*d[1])
        captured=[]
        def tap(_layer,args):captured.append(args[0][:,0].detach().numpy())
        with_hook=den.out[0].register_forward_pre_hook(tap)
        try:
            k=M.shortcut_ladder(cfg)[1]
            code=torch.full_like(action,M.shortcut_code(0,k,den.k_max))
            a=den.step((zp,g,zv),code,action,(model.belief.memory(belief),record[:,None]),fix,cache)[0][0][:,0]
        finally:
            with_hook.remove()
        assert len(captured)==1
        stem.append(captured[0].reshape(2,size,81,-1).transpose(1,0,2,3).astype('float16'))
        target.append(y.transpose(0,1).numpy())
        prediction=a.reshape(2,size,81,-1)
        # Paper-style local maps on an identical half-signal latent of the observed later outcome.
        code=torch.full_like(action,M.shortcut_code(den.k_max//2,den.k_max.bit_length()-1,den.k_max))
        same=lambda x:x[size:].repeat(2,*([1]*(x.ndim-1)))
        z=(.5*zp+.5*same(p[:,None]),g,.5*zv+.5*same(v[:,None]))
        cond=(model.belief.memory(belief),record[:,None])
        full=den.step(z,code,action,cond,fix,cache)[0][0][:,0]
        null=den.step(z,code,torch.full_like(action,-1),cond,fix,cache)[0][0][:,0]
        stats={'first':vector_metrics(y[1]-y[0],prediction[1]-prediction[0]),
               'null_map':vector_metrics(y[1]-y[0],full[size:]-null[size:]),
               'paired_conditions':vector_metrics(y[1]-y[0],full[size:]-full[:size])}
        result.extend(dict(episode=part[i]['episode'],key=part[i]['key'],prior=part[i]['prior'],
                      **{a:{b:v[i] for b,v in z.items()} for a,z in stats.items()}) for i in range(size))
    return result,np.concatenate(stem),np.concatenate(target)


def main():
    torch.set_num_threads(2)
    model,cfg=load_world(SOURCE.F.V2,CPU)
    eps=D.load_split(cfg)['dev']
    out={}; bank={}
    for cohort,data in pairs(eps).items():
        out[cohort],bank[f'{cohort}_features'],bank[f'{cohort}_targets']=measure(model,cfg,eps,cohort,data)
        bank[f'{cohort}_episode']=np.array([r['episode'] for r in data])
        print(cohort,len(data),{k:round(float(np.mean([r[k]['mass'] for r in out[cohort]])),4) for k in ('null_map','paired_conditions')},flush=True)
        (HERE/'run/pacman_effects.json').write_text(json.dumps(out,indent=2)+'\n')
    bank['weight']=model.denoiser.out[0].weight.detach().numpy()
    bank['bias']=model.denoiser.out[0].bias.detach().numpy()
    np.savez(HERE/'run/pacman_head_bank.npz',**bank)


if __name__=='__main__':main()
