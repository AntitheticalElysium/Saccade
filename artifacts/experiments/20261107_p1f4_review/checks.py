"""Independent CPU audit of live F4 sources. Does not edit or run Claude's jobs."""
import os
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
import ast, copy, hashlib, importlib, json, math, subprocess, sys, types
from pathlib import Path
from typing import Dict, Optional
from unittest.mock import patch
import numpy as np
import torch
from saccade import model as M, train as TR

HERE = Path(__file__).resolve().parent
F4 = importlib.import_module('artifacts.experiments.20261106_p1f4.train_p1f4')
TEST = importlib.import_module('saccade.tests.test_m0')

def reference():
    # Execute the ACTUAL pinned reference function, not the test suite's transcription.
    p=TR.ROOT/'third_party/sources/nicklashansen__dreamer4/dreamer4/train_dynamics.py'
    tree=ast.parse(p.read_text())
    fns=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ('dynamics_pretrain_loss','_emax_from_kmax')]
    scope=dict(torch=torch, math=math, Dict=Dict, Optional=Optional)
    exec(compile(ast.Module(body=fns,type_ignores=[]),str(p),'exec'),scope)
    c, den=TEST._f4(TR.load_cfg(),factorised=False)
    B,T,k=4,3,8
    x,mem,_,act,fix,dims=TEST._den_inputs(c,B,T,seed=2)
    mem.requires_grad_(True)
    ep,valid=torch.zeros(B,T,dtype=torch.long),torch.ones(B,T,dtype=torch.bool)
    boot=torch.tensor([False,False,False,True])
    torch.manual_seed(13)
    sig,stp=M.shortcut_levels((B,T),k,boot,torch.device('cpu'))
    noise=tuple(torch.randn_like(t) for t in x)
    sizes=[a[0,0].numel() for a in x]
    flat=lambda parts:torch.cat([a.flatten(2) for a in parts],-1)
    unflat=lambda z:tuple(a.reshape(*z.shape[:2],*d) for a,d in zip(z.split(sizes,2),dims))
    class Dyn:
        def __call__(self,actions,step,signal,z,**kw):
            rows=slice(B-1,None) if len(z)==1 else slice(None)
            out=den(unflat(z.squeeze(2)),M.shortcut_code(signal,step,k),actions,mem[rows],fix[rows],ep[rows],valid[rows])
            return flat(out).unsqueeze(2),None
    scope['_sample_step_excluding_dmin']=lambda *args:(2.**-stp[-1:].float(),stp[-1:])
    scope['_sample_tau_for_step']=lambda *args:(sig.float()/k,sig)
    results={}
    for start in (False,True):
        params=list(den.parameters())+[mem]
        ours=M.shortcut_loss(den,x,act,mem,fix,ep,valid,c['edm']['shortcut'],boot,start,[(sig,stp)],noise).mean()
        ga=torch.autograd.grad(ours,params,allow_unused=True)
        with patch.object(torch,'randn_like',lambda z:flat(noise).unsqueeze(2)):
            theirs,_=scope['dynamics_pretrain_loss'](Dyn(),z1=flat(x).unsqueeze(2),actions=act,act_mask=None,
                k_max=k,B_self=1,step=2 if start else 0,bootstrap_start=1)
        gb=torch.autograd.grad(theirs,params,allow_unused=True)
        diffs=[(a-b).abs().max().item() for a,b in zip(ga,gb) if a is not None and b is not None]
        assert all((a is None)==(b is None) for a,b in zip(ga,gb))
        worst=max(diffs)
        assert torch.allclose(ours,theirs,rtol=1e-5,atol=1e-7),(ours,theirs)
        assert worst<1e-6,worst
        results[str(start)]={'ours':ours.item(),'reference':theirs.item(),'max_gradient_abs_difference':worst,
                              'memory_gradient_norm':ga[-1].norm().item()}
    return {'reference_file_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'warmup_and_bootstrap':results}

def resume():
    p=F4.HERE/'checks'
    if not all((p/n/'ckpt_02.pt').exists() for n in ('straight','resumed')):return {'pending':True}
    a,b=[torch.load(p/n/'ckpt_02.pt',map_location='cpu',weights_only=False) for n in ('straight','resumed')]
    rows=[]
    for k,v in a['model'].items():
        w=b['model'][k]
        if not torch.equal(v,w):rows.append({'name':k,'max_abs':float((v-w).abs().max()),'differing_elements':int((v!=w).sum())})
    return {'states':[a['state'],b['state']],'different_tensors':rows,
            'max_abs':max([r['max_abs'] for r in rows],default=0.),'bitwise_equal':not rows}

def legacy():
    source=subprocess.check_output(['git','show','HEAD:saccade/model.py'],text=True,cwd=TR.ROOT)
    mod=types.ModuleType('_f4_review_legacy_model')
    mod.__file__=str(TR.ROOT/'saccade/model.py')
    sys.modules[mod.__name__]=mod
    exec(compile(source,mod.__file__,'exec'),mod.__dict__)
    ck=torch.load(F4.CONTROL,map_location='cpu',weights_only=False)
    cfg=ck['cfg']; sd={k[len('denoiser.'):]:v for k,v in ck['model'].items() if k.startswith('denoiser.')}
    old,new=mod.Denoiser(cfg).eval(),M.Denoiser(cfg).eval()
    old.load_state_dict(sd);new.load_state_dict(sd)
    x,mem,noise,act,fix,dims=TEST._den_inputs(cfg,1,3,seed=8)
    ep,va=torch.zeros(1,3,dtype=torch.long),torch.ones(1,3,dtype=torch.bool)
    with torch.no_grad():
        outputs=[d(x,noise,act,mem,fix,ep,va) for d in (old,new)]
        assert all(torch.equal(a,b) for a,b in zip(*outputs))
        sl=lambda a:a[:,-1:]
        samples=[module.sample(d,dims,sl(act),sl(mem),sl(fix),d.new_cache(),cfg,torch.Generator().manual_seed(7))
                 for module,d in ((mod,old),(M,new))]
        assert all(torch.equal(a,b) for a,b in zip(*samples))
    return {'baseline_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True,cwd=TR.ROOT).strip(),
            'actual_F3_denoiser_weights':True,'CPU_chunked_outputs_bitwise_equal':True,'CPU_cascade_samples_bitwise_equal':True}

def main():
    torch.set_num_threads(1)
    out={'reference':reference(),'resume':resume(),'legacy':legacy()}
    out['source_sha256']={str(p.relative_to(TR.ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in
        [TR.ROOT/'saccade/model.py',TR.ROOT/'saccade/train.py',F4.HERE/'train_p1f4.py',F4.HERE/'checks.py']}
    (HERE/'CHECKS.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out,indent=2),flush=True)

if __name__=='__main__':main()
