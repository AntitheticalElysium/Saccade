"""TEACHER_PLAN.md: CPU fixed-output teacher mechanics; no training changes."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ.setdefault('JAX_PLATFORMS','cpu')
import importlib,json
from pathlib import Path
import numpy as np
import torch
from saccade import model as M, data as D, train as TR
from saccade.eval import s1 as S, gates as G

T=importlib.import_module('artifacts.experiments.20261101_regression_localization.trace')
HERE=Path(__file__).resolve().parent


def main():
    torch.set_num_threads(4)
    L=S.first_episodes(dict(np.load(S.LABELS/'s0_dev_labels.npz')),200)
    so=np.r_[0,np.cumsum(L['ep_T']+1)];eps=S.episodes(L);grids=G.episode_grids(L)
    result={'scope':'CPU float32 local pixel-mean derivatives, not parameter gradients or a joint-training intervention',
            'plan_sha256':TR.file_sha256(HERE/'TEACHER_PLAN.md'),'models':{}}
    for w in ('p1f','beta'):
        path=T.WORLDS[w]/'ckpt_10.pt';ck=torch.load(path,map_location='cpu',weights_only=False);cfg=ck['cfg']
        model=M.M0(cfg);model.load_state_dict(ck['model']);model.eval().requires_grad_(False)
        weight=1/float(model.harmoniser.log_sigma.exp()[1]);width=cfg['belief']['width']
        result['models'][w]={'sha256':TR.file_sha256(path),'g2_weight':weight,'policies':{}}
        for policy in ('random','guided'):
            z=np.load(HERE/f'timeline/{w}10_{policy}.npz');pick=np.arange(0,len(z['random__episode']),2)
            ee=z['random__episode'][pick];tt=z['random__t'][pick]
            rules={int(k):tuple(v) for k,v in json.loads((T.PM.HERE/'map.json').read_text())['rule'].items()}
            windows=T.PM.window_of_state(L,rules) if policy=='guided' else None
            frames=[];fix=[];block=[];mob=[]
            for e,t in zip(ee,tt):
                ep=eps[e];rng=np.random.default_rng([cfg['p1']['monitor']['fixed_fixation_seed'],ep.shard,ep.slot])
                fx=[D.fixation_prior(rng,()) for _ in range(t+1)][-1]
                if windows is not None and windows[so[e]+t-1,0]>=0:fx=tuple(windows[so[e]+t-1])
                frames.append(D.RP.episode_fields(ep.shard,ep.slot)['observations'][t]);fix.append(fx)
                cell=M.window(torch.tensor(fx)).numpy();r,c=np.minimum(cell,62)//9,np.minimum(cell,62)%9
                block.append(np.where(cell<63,L['s_view'][so[e]+t,r,c],-1))
                mob.append(np.where(cell<63,grids[e]['grid'][t,r,c],-1))
            img=torch.stack(frames);fix=torch.tensor(fix);cells=M.window(fix)
            bp=torch.as_tensor(z['random__real_features'][pick,:width]).float()
            with torch.no_grad():
                pc=model.perception(img,fix)
                mt,st=model.pixels(model.tsp.predict(bp,pc.p,pc.v,cells),pc.v,cells)
            pix=M.cell_pixels(M.crop(img,fix));y=pix.float()/127.5-1
            mu=mt.float().detach().requires_grad_(True);ls=st.float().detach().clamp_min(-7);s=ls.exp()
            nll=M.pixel_nll(mu,ls,pix);beta=s*nll;mse=(mu-y).square()
            floor=torch.where((pix==0)|(pix==255),torch.zeros_like(y),M.pixel_nll(y,ls,pix))*s
            centered=beta-floor.detach()
            assert float(centered.detach().min())>-1e-4,float(centered.detach().min())
            grad={k:torch.autograd.grad(v.sum(),mu,retain_graph=True)[0].detach() for k,v in
                  [('mse',mse),('nll',nll),('beta',beta),('centered',centered)]}
            equal=float((grad['beta']-grad['centered']).abs().max());assert equal==0,equal
            vals={'mse':mse.detach(),'nll':nll.detach(),'beta':beta.detach(),'floor':floor.detach()}
            light=L['s_light'][so[ee]+tt];mapc=cells.numpy()<63;mb=np.stack(mob);bl=np.stack(block)
            masks={'all':np.ones(mapc.shape,bool),'map_day':mapc&(light[:,None]>=.7),
                   'map_night':mapc&(light[:,None]<=.3),'hud':~mapc,
                   'zombie':mb==1,'cow':mb==2,'skeleton':mb==3,'arrow':mb==4,
                   'coal':mapc&(bl==8)&(mb==0),'iron':mapc&(bl==9)&(mb==0)}
            ed=(pix==0)|(pix==255);over=(mu.detach()<-1)|(mu.detach()>1)
            correct_over=((pix==0)&(mu.detach()<-1))|((pix==255)&(mu.detach()>1))
            o={'frames':len(ee),'centering_mean_gradient_max_difference':equal,'groups':{},
               'output_range':{'min':float(mu.detach().min()),'max':float(mu.detach().max()),
                   'fraction_outside_display_range':float(over.float().mean()),
                   'fraction_correct_absorbing_edge_overshoot':float(correct_over.float().mean()),
                   'clamped_mse':float((mu.detach().clamp(-1,1)-y).square().mean())},
               'pixel_strata':{}}
            for name,mask in [('edge',ed),('interior',~ed)]:
                o['pixel_strata'][name]={'pixels':int(mask.sum()),
                    'loss':{k:float(v[mask].mean()) for k,v in vals.items()},
                    'mean_absolute_mean_derivative':{k:float(g[mask].abs().mean()) for k,g in grad.items()},
                    'clamped_mse':float((mu.detach().clamp(-1,1)-y).square()[mask].mean())}
            for name,mask in masks.items():
                mask=torch.as_tensor(mask)
                if not mask.any():o['groups'][name]={'cells':0};continue
                r={'cells':int(mask.sum()),'loss':{k:float(v[mask].mean()) for k,v in vals.items()},
                   'mean_absolute_mean_derivative':{k:float(g[mask].abs().mean()) for k,g in grad.items()}}
                r['floor_fraction_of_beta_value']=r['loss']['floor']/max(r['loss']['beta'],1e-20)
                r['beta_over_mse_derivative']=r['mean_absolute_mean_derivative']['beta']/max(r['mean_absolute_mean_derivative']['mse'],1e-20)
                o['groups'][name]=r
            o['g2_logsigma_gradient_shift_if_only_floor_subtracted']=float(floor.mean())*weight
            result['models'][w]['policies'][policy]=o
            print(w,policy,o['groups']['all'],'shift',o['g2_logsigma_gradient_shift_if_only_floor_subtracted'],flush=True)
        del model,ck
    (HERE/'teacher.json').write_text(json.dumps(result,indent=2)+'\n')
    print('DONE',HERE/'teacher.json',flush=True)


if __name__=='__main__':main()
