"""One complete CPU/reference-Mamba optimizer step: current vs three training-only candidates.

Uses immutable F2 world and AdamW state, real old-corpus stream chunks and frozen
teacher targets. Neither production files nor any running process are modified.
The reference-Mamba CPU execution is NOT a CUDA kernel qualification.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['JAX_PLATFORMS']='cpu'
os.environ.setdefault('OMP_NUM_THREADS','2')
os.environ.setdefault('MKL_NUM_THREADS','2')
import copy
from functools import partial
import importlib
import json
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from saccade import model as M, train as TR, data as D
C=importlib.import_module('artifacts.experiments.20261105_compute_audit.candidates')
CHECK=importlib.import_module('artifacts.experiments.20261105_compute_audit.check_cpu')
HERE=Path(__file__).resolve().parent


def main():
    torch.set_num_threads(2)
    ck=torch.load(CHECK.CK,map_location='cpu',weights_only=False)
    cfg=copy.deepcopy(ck['cfg'])
    # These two declared execution changes apply to BOTH sides, solely to enable
    # a CPU comparison; retain every objective, gradient route and model width.
    cfg['belief']['backend']='reference';cfg['p1']['precision']='float32'
    a=M.M0(cfg);a.load_state_dict(ck['model']);a.train();a.denoiser.checkpoint=True
    b=copy.deepcopy(a)
    o=cfg['optimizer']
    opts=[torch.optim.AdamW(m.param_groups(),lr=o['lr'],betas=tuple(o['betas']),eps=o['eps']) for m in (a,b)]
    for opt in opts:opt.load_state_dict(copy.deepcopy(ck['opt']))
    del ck
    eps=D.load_split(cfg)['train'];offsets=D.frame_offsets(eps)
    streams=D.Streams(eps,1,cfg['data']['context_prefix'],seed=71907,targets_offsets=offsets)
    targets=np.load(TR.ROOT/cfg['p1']['out_dir']/'targets/change_targets.npy',mmap_mode='r')
    carry=a.belief.initial(1,'cpu');cache=torch.zeros(1,9,256)
    with torch.no_grad():_,carry,cache=TR.p1_losses(a,streams.next(4),carry,cache,targets,cfg)
    chunk=streams.next(4)
    rng=torch.get_rng_state().clone()
    out=[];states=[]
    for m,opt,new in zip((a,b),opts,(False,True)):
        torch.set_rng_state(rng.clone());opt.zero_grad(set_to_none=True)
        scale=[]
        def pixels(feat,v,cells):
            if not scale:
                vv=v.unsqueeze(-2).expand(*cells.shape,v.shape[-1])
                scale.append(m.pixels.scale(torch.cat([vv,m.pixels.cell(cells)],-1)))
            return m.pixels.mean(feat),scale[0]
        def run():
            terms,c,cache2=TR.p1_losses(m,chunk,copy.deepcopy(carry),cache.clone(),targets,cfg)
            loss=m.harmoniser(TR.groups(terms))+terms['noise'];loss.backward()
            grad=CHECK.grads(m,[])
            norm=torch.nn.utils.clip_grad_norm_(m.parameters(),o['grad_clip'])
            opt.step()
            return terms,c,cache2,loss,grad,norm,torch.get_rng_state().clone()
        if new:
            with patch.object(M.Attention,'attend',C.grouped_attention), \
                 patch.object(M,'checkpoint',partial(M.checkpoint,preserve_rng_state=False)), \
                 patch.object(m.pixels,'forward',pixels):
                result=run()
        else:result=run()
        out.append(result)
        states.append({k:v.detach().clone() for k,v in m.state_dict().items()})
    x,y=out
    report={'execution':'CPU/reference Mamba/FP32, both sides','scope':'One real-data full objective/backward/clipped AdamW step with trained moments; not GPU timing or long-training equivalence.',
        'world_checkpoint_sha256':TR.file_sha256(CHECK.CK),
        'terms_max_abs':max(float((x[0][k]-y[0][k]).detach().abs()) for k in x[0]),
        'total_loss_abs':float((x[3]-y[3]).detach().abs()),
        'raw_gradient_max_abs':CHECK.compare_grads(x[4],y[4]),
        'clip_norm_abs':float((x[5]-y[5]).abs()),
        'updated_parameter_or_buffer_max_abs':CHECK.compare_grads(*states),
        'predicted_belief_cache_max_abs':CHECK.gap(x[2],y[2]),
        'rng_equal':torch.equal(x[6],y[6]),'nonzero_gradient_tensors':sum(bool(g.abs().max()>0) for g in x[4].values())}
    report['passed']=(report['terms_max_abs']==0 and report['total_loss_abs']==0 and report['raw_gradient_max_abs']<1e-5
        and report['updated_parameter_or_buffer_max_abs']<1e-6 and report['predicted_belief_cache_max_abs']==0 and report['rng_equal'])
    (HERE/'TRAINING_STEP.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)
    assert report['passed'],report


if __name__=='__main__':main()
