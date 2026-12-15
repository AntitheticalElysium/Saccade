"""Actual P1 autograd connectivity: do grounded outcome losses train the denoiser? No optimizer steps."""
import os
os.environ.setdefault('JAX_PLATFORMS','cpu')
import importlib,json
from pathlib import Path
import numpy as np
import torch
from saccade import model as M,data as D,train as TR

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
FT=importlib.import_module('artifacts.experiments.20261030_fovea_placement.finetune')
G=importlib.import_module('artifacts.experiments.20261030_p1_guided.train_guided')


def main():
    torch.set_num_threads(4);out={'scope':'Native P1 connectivity on two carried streams; no optimizer step or whole-run attribution.','models':{}}
    for world,folder in [('p1f','20261030_p1_guided'),('beta','20261101_beta_tsp')]:
        path=ROOT/f'artifacts/experiments/{folder}/run/ckpt_05.pt'
        ck=torch.load(path,map_location='cuda',weights_only=False);cfg=ck['cfg']
        streams=FT.GuidedStreams(D.load_split(cfg)['train'],16,8,seed=ck['world_seed'],
             targets_offsets=D.frame_offsets(D.load_split(cfg)['train']),place=np.load(G.M05.PLACE))
        streams.load_state(ck['streams']);chunk=D.select(streams.next(64),np.arange(2))
        model=M.M0(cfg).cuda();model.load_state_dict(ck['model']);model.train();model.denoiser.checkpoint=True
        torch.set_rng_state(ck['rng']['cpu'].cpu());torch.cuda.set_rng_state(ck['rng']['cuda'].cpu())
        targets=np.load(ROOT/cfg['p1']['out_dir']/'targets/change_targets.npy',mmap_mode='r')
        terms,_,_=TR.p1_losses(model,chunk,M.carry_rows(ck['carry'],np.arange(2)),ck['cache'][:2],targets,cfg)
        named=list(model.named_parameters());params=[p for n,p in named]
        z={'checkpoint_sha256':TR.file_sha256(path),'terms':{}}
        for term in ('g1','reward','cont','tsp','rec'):
            gg=torch.autograd.grad(terms[term],params,retain_graph=True,allow_unused=True)
            per={}
            for (name,p),grad in zip(named,gg):
                g=name.split('.')[0];x=per.setdefault(g,{'connected_tensors':0,'nonzero_tensors':0,'squared_norm':0.})
                if grad is not None:
                    x['connected_tensors']+=1;x['nonzero_tensors']+=int(bool(grad.any()))
                    x['squared_norm']+=float(grad.detach().float().square().sum())
            z['terms'][term]={'value':float(terms[term].detach()),'groups':per}
            if term=='g1':assert per['denoiser']['squared_norm']>0
            else:assert per['denoiser']['connected_tensors']==0
        out['models'][world]=z
        print(world,{t:x['groups']['denoiser'] for t,x in z['terms'].items()},flush=True)
        del model,terms,gg,ck;torch.cuda.empty_cache()
    (HERE/'gradient_routes.json').write_text(json.dumps(out,indent=2)+'\n')
    print('DONE',HERE/'gradient_routes.json',flush=True)


if __name__=='__main__':main()
