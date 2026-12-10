"""Native saved-checkpoint full temporal gradient routes; norms are not Adam update shares."""
import os
os.environ.setdefault('JAX_PLATFORMS','cpu')
os.environ.setdefault('OMP_NUM_THREADS','4')
import importlib
import json
from pathlib import Path
import numpy as np
import torch
from saccade import data as D, model as M, train as TR

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
FT=importlib.import_module('artifacts.experiments.20261030_fovea_placement.finetune')
M05=importlib.import_module('artifacts.experiments.20261030_m05_guided_fovea.finetune')


def main():
    torch.set_num_threads(4)
    out={}
    for world,folder in [('base',ROOT/'artifacts/saccade_m0/p1_world1'),('p1f',ROOT/'artifacts/experiments/20261030_p1_guided/run')]:
        for c in (5,10):
            path=folder/f'ckpt_{c:02d}.pt'
            ck=torch.load(path,weights_only=False,map_location='cuda');cfg=ck['cfg']
            split=D.load_split(cfg)
            ss=FT.GuidedStreams(split['train'],16,8,seed=1,targets_offsets=D.frame_offsets(split['train']),
                                place=np.load(M05.PLACE) if world=='p1f' else None)
            ss.load_state(ck['streams']);chunk=D.select(ss.next(64),np.arange(2))
            model=M.M0(cfg).cuda();model.load_state_dict(ck['model']);model.train();model.denoiser.checkpoint=True
            torch.set_rng_state(ck['rng']['cpu'].cpu());torch.cuda.set_rng_state(ck['rng']['cuda'].cpu())
            targets=np.load(ROOT/cfg['p1']['out_dir']/'targets/change_targets.npy',mmap_mode='r')
            terms,_,_=TR.p1_losses(model,chunk,M.carry_rows(ck['carry'],np.arange(2)),ck['cache'][:2],targets,cfg)
            named=list(model.perception.named_parameters());params=[p for _,p in named]
            group=lambda n:'fovea' if n.startswith('fovea.') else 'lighting' if n.startswith('light.') else 'periphery'
            vecs={};norms={}
            weight={t:1/float(model.harmoniser.log_sigma.exp()[0 if t=='g1' else 2 if t in ('reward','cont') else 1]) for t in terms}
            weight['noise']=1.
            for term,loss in terms.items():
                gg=torch.autograd.grad(loss,params,allow_unused=True,retain_graph=True)
                vecs[term]={}
                for g in ('periphery','fovea','lighting'):
                    v=torch.cat([(torch.zeros_like(p) if grad is None else grad).detach().float().flatten().cpu()
                                 for (n,p),grad in zip(named,gg) if group(n)==g])
                    vecs[term][g]=v*weight[term]
                norms[term]={g:float(v.norm()) for g,v in vecs[term].items()}
            relationships={}
            for g in ('periphery','fovea','lighting'):
                total=sum(v[g] for v in vecs.values())
                relationships[g]={'combined_gradient_norm':float(total.norm()),
                    'cosine_tsp_reward':float(torch.nn.functional.cosine_similarity(vecs['tsp'][g][None],vecs['reward'][g][None])),
                    'cosine_rec_reward':float(torch.nn.functional.cosine_similarity(vecs['rec'][g][None],vecs['reward'][g][None]))}
            name=f'{world}{c:02d}'
            out[name]={'weighted_route_norms':norms,'relationships':relationships,'loss_weight':weight,
                       'checkpoint_sha256':TR.file_sha256(path),'scope':'two native streams, next 64 frames, full temporal paths; no optimizer step'}
            print(name,norms,flush=True)
            (HERE/'routes.json').write_text(json.dumps(out,indent=2))
            del model,ck,terms,loss,gg,vecs;torch.cuda.empty_cache()


if __name__=='__main__':main()
