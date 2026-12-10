"""Same first batch/weights/RNG, three separate backward passes; no retained full training graph."""
import hashlib
import importlib
import json
import math
import numpy as np
import torch
F=importlib.import_module('artifacts.experiments.20261031_grounding_loss_review.followup.forks')

def main():
    torch.set_num_threads(4)
    ck=torch.load(F.BASE,map_location=F.DEV,weights_only=False);cfg=ck['cfg'];del ck['opt']
    split=F.D.load_split(cfg)
    ss=F.FT.GuidedStreams(split['train'],16,8,seed=ck['world_seed'],targets_offsets=F.D.frame_offsets(split['train']),place=np.load(F.M05.PLACE))
    ss.load_state(ck['streams']);chunk=ss.next(64)
    h=hashlib.sha256()
    for k in sorted(chunk):h.update(k.encode());h.update(np.ascontiguousarray(chunk[k]).tobytes())
    m=F.M.M0(cfg).to(F.DEV);m.load_state_dict(ck['model']);m.train();m.denoiser.checkpoint=True
    targets=np.load(F.ROOT/cfg['p1']['out_dir']/'targets/change_targets.npy',mmap_mode='r')
    params=tuple(m.parameters());vectors=[]
    for mode in ('other','mse','nll'):
        torch.set_rng_state(ck['rng']['cpu'].cpu());torch.cuda.set_rng_state(ck['rng']['cuda'].cpu())
        captured=[];hook=m.pixels.register_forward_hook(lambda m,x,y:captured.append(y))
        terms,_,_=F.TR.p1_losses(m,chunk,ck['carry'],ck['cache'],targets,cfg);hook.remove()
        sig=m.harmoniser.log_sigma.exp()[m.harmoniser.groups.index('G2')]
        if mode=='other':
            terms['tsp']=0*terms['tsp'];loss=m.harmoniser(F.TR.groups(terms))+terms['noise']
        elif mode=='mse':loss=terms['tsp']/sig
        else:
            mu,ls=captured[0];P=cfg['data']['context_prefix']
            pix=F.M.cell_pixels(F.M.crop(torch.as_tensor(chunk['frames'][:,P:],device=F.DEV),torch.as_tensor(chunk['fixation'][:,P:],device=F.DEV)))
            loss=F.M.pixel_nll(mu,ls.detach(),pix).mean()/sig
        del terms,captured
        grads=torch.autograd.grad(loss,params,allow_unused=True)
        vectors.append([None if g is None else g.detach().float().cpu() for g in grads])
        del grads,loss
        if mode=='nll':del mu,ls,pix
        torch.cuda.empty_cache();print('calibration gradient complete',mode,flush=True)
    aa=bb=cc=rr=0.
    for p,g0,gm,gn in zip(params,*vectors):
        z=torch.zeros_like(p,device='cpu');g0=z if g0 is None else g0;gm=z if gm is None else gm;gn=z if gn is None else gn
        aa+=float(gm.square().sum());bb+=float((g0*gm).sum());cc+=float(g0.square().sum());rr+=float((g0+gn).square().sum())
    gain=(-bb+math.sqrt(bb*bb+aa*(rr-cc)))/aa
    assert gain>0 and math.isfinite(gain)
    result=dict(gain=gain,nll_total_gradient_norm=math.sqrt(rr),predicted_scaled_mse_total_norm=math.sqrt(cc+2*gain*bb+gain*gain*aa),
                unscaled_mse_total_norm=math.sqrt(cc+2*bb+aa),first_batch_sha256=h.hexdigest(),base_sha256=F.TR.file_sha256(F.BASE),
                script_sha256=F.TR.file_sha256(__file__),scope='Initial total gradient norm; separate backwards under restored RNG, zero optimizer steps')
    (F.HERE/'SM').mkdir(exist_ok=True);(F.HERE/'SM/calibration.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)

if __name__=='__main__':main()
