"""Independent actual-checkpoint B8 head-cut parity; no encoder forward/GPU/step.

Compare corrected Part-B microbatch cotangents against one monolithic source
objective on synthetic native hidden states. All three real BN cohorts are whole.
"""
from __future__ import annotations
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['OMP_NUM_THREADS']='2'
os.environ['MKL_NUM_THREADS']='2'
os.environ['OPENBLAS_NUM_THREADS']='2'
import copy
import gc
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time

import torch
from torch.nn import functional as F

torch.set_num_threads(2)
ROOT=Path(__file__).resolve().parents[3]
V2=ROOT/'artifacts/experiments/20261017_backbone_mechanism_review/part_b_v2.py'
sys.path.insert(0,str(V2.parent))
spec=importlib.util.spec_from_file_location('part_b_v2_review_target',V2)
M=importlib.util.module_from_spec(spec);spec.loader.exec_module(M)


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def rel(a,b):return float((a.double()-b.double()).norm()/a.double().norm().clamp_min(1e-20))


def reference(enc,world,proj,pred,h,actions):
    b,t=actions.shape[0],4
    leaf=h.clone().requires_grad_(True)
    z=enc.projector(leaf[:,0]).reshape(b,t,1,192)
    zp=proj(leaf[:,1:].reshape(-1,192)).reshape(b,t,81,192)
    pc=world.teacher(z,actions,backend='reference').predicted
    prev,cur,target=(zp[:,a:c].flatten(0,1) for a,c in ((0,2),(1,3),(2,4)))
    candidates,router=pred(prev,cur,actions[:,1:3].flatten())
    err=(candidates-target[:,:,None]).square().mean(-1);best=err.argmin(-1)
    choose=lambda e:e.gather(-1,best[...,None]).mean()
    values={
        'cls_pred':(pc-z[:,1:]).square().mean(),
        'cls_sigreg':.09*M.SIGReg(17,1024)(z[:,:,0].transpose(0,1),torch.Generator().manual_seed(77)),
        'patch_mse_input':choose((candidates-target.detach()[:,:,None]).square().mean(-1)),
        'patch_mse_target':choose((candidates.detach()-target[:,:,None]).square().mean(-1)),
        'router_ce':.1*F.cross_entropy(router.flatten(0,1),best.flatten()),
    }
    rng=torch.Generator().manual_seed(88);pick=torch.randperm(b*81,generator=rng)[:512]
    flat=zp.permute(1,0,2,3).reshape(t,b*81,192)
    values['patch_sigreg']=.0225*M.SIGReg(17,1024)(flat[:,pick],rng)
    grads={name:torch.autograd.grad(v,leaf,retain_graph=True)[0].detach() for name,v in values.items()}
    direct_loss=values['cls_pred']+values['cls_sigreg']+choose(err)+values['router_ce']+values['patch_sigreg']
    direct=torch.autograd.grad(direct_loss,leaf)[0].detach()
    out=dict(terms={name:float(v.detach()) for name,v in values.items()},
             direct_total=float(direct_loss.detach()),gradient_addition_relative_error=rel(direct,sum(grads.values())))
    assert out['gradient_addition_relative_error']<2e-5
    return grads,out


def main():
    start=time.time();source_sha=sha(V2)
    path=ROOT/'artifacts/eda/spatial_encoder_v1/stage2_mop_sig_s1/step-001000.pt'
    ck=M.load(path)
    enc,world,proj,pred,pre,mapping=M.build_models(ck)
    a=tuple(copy.deepcopy(m) for m in (enc,world,proj,pred))
    torch.manual_seed(2026111302)
    h=F.layer_norm(torch.randn(8*4,82,192),(192,))
    actions=torch.randint(17,(8,3))
    got,losses,checks=M.head_cotangents(enc,world,proj,pred,h,actions,0,predictor_micro=3)
    want,ref=reference(*a,h,actions)
    errors={name:rel(want[name],got[name]) for name in M.TERMS}
    limits={name:2e-5 for name in M.TERMS}
    assert all(errors[n]<limits[n] for n in errors),errors
    loss_error=abs(ref['direct_total']-losses['total_functional_loss'])
    assert loss_error<2e-5,loss_error
    checkpoint_backbone_names=['backbone.'+n for n,_ in enc.backbone.named_parameters()]
    assert [m['name'] for m in mapping]==checkpoint_backbone_names
    result=dict(test='Actual checkpoint source-head parity on synthetic B8,T4 hidden states',status='passed',CPU_only=True,
                threads=torch.get_num_threads(),dtype='float32',Mamba_backend='reference',no_encoder_forward=True,
                checkpoint=str(path),checkpoint_sha256=M.sha(path),review_target_sha256=source_sha,
                review_target_changed_during_test=source_sha!=sha(V2),predictor_microbatch_windows=3,
                head_cotangent_relative_errors=errors,direct_total_loss_absolute_error=loss_error,
                direct_gradient_addition_relative_error=ref['gradient_addition_relative_error'],
                v2_checks=checks,baseline_loss_terms=ref['terms'],v2_losses=losses,
                optimizer_mapping=dict(backbone_parameters=len(mapping),parameter_count=pre.numel(),
                                       group_counts={str(g):sum(m['optimizer_group']==g for m in mapping) for g in (0,1)},
                                       all_backbone_names_order_match=True,
                                       saved_state_identity_assertions='build_models executed its source identity/shape/order assertions'),
                source_sha256={str(Path(__file__).relative_to(ROOT)):sha(__file__)},elapsed_seconds=time.time()-start,
                limits=['Synthetic hidden states, one checkpoint; not corpus-specific loss replication.',
                        'CPU FP32 reference Mamba; not original GPU BF16/Triton arithmetic.',
                        'The head parity test does not itself measure actual ViT gradients; separate actual-source VJP test is saved.'])
    dest=ROOT/'artifacts/eda/mechanistic_spatial_audit_v1/part_b_head_review_cpu.json'
    dest.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
