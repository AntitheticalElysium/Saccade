"""Investigate cached/current depth1 mismatch without changing any tolerance."""
import os
os.environ.setdefault('TRITON_F32_DEFAULT','ieee')
import json,torch
from torch.nn import functional as F
from shared import ROOT,HERE,OUT,BASE,Readers,load,save,write,pins
import dv16 as DV
import direct_train as BT
from d4mj.train import autocast_context

def main():
    torch.set_num_threads(4);torch.manual_seed(20261018);config=BT.settings();p=load(BASE/'panel.pt')
    w=DV.load_world('paired',None);reader=Readers();old=load(BASE/'transport/recursion_samples_D_parent_ref.pt')[:8,0,0]
    results={};tokens={}
    for variant in ('original_no_grad','new_no_grad','new_inference','original_requires_false','original_full_lastLN'):
        if variant=='original_requires_false':w.requires_grad_(False)
        mode=torch.inference_mode() if variant=='new_inference' else torch.no_grad()
        with mode:
            if variant.startswith('original'):
                frames=p['tokens'][:8,1:16].float().repeat_interleave(1,0)
                hist=[frames[:,j] for j in range(15)]
                ctx=torch.stack(hist[-15:],1).cuda();ac=F.pad(p['actions'][:8,1:16].cuda(),(0,1))
            else:
                ctx=p['tokens'][:8,1:16].float().repeat_interleave(1,0).cuda()
                ac=F.pad(p['actions'][:8,1:16],(0,1)).repeat_interleave(1,0).cuda()
            fr=torch.cat([ctx,torch.zeros_like(ctx[:,:1])],1)
            with autocast_context(config):
                b,a=w.backbone_full(fr,ac);ref=w.reference(fr,ac,b,a)
                if variant=='original_full_lastLN':o=F.layer_norm(ref.float(),(192,))[:,14]
                else:o=F.layer_norm(ref[:,14].float(),(192,))
            x=o.half().cpu();tokens[variant]=x
            d=reader.decode(x.float());do=reader.decode(old.float())
            results[variant]=dict(max_abs=float((x.float()-old.float()).abs().max()),
                MSE=float((x.float()-old.float()).square().mean()),bit_equal=torch.equal(x,old),
                mob_changed={k:int((d['mob'][k]!=do['mob'][k]).sum()) for k in ('real','bank')},
                health_max_abs=float((d['hud'][...,0]-do['hud'][...,0]).abs().max()))
    for a in tokens:
        results[a]['vs_original_max_abs']=float((tokens[a].float()-tokens['original_no_grad'].float()).abs().max())
    payload=dict(results=results,torch_version=torch.__version__,cuda=torch.version.cuda,
        matmul_precision=torch.get_float32_matmul_precision(),TF32=torch.backends.cuda.matmul.allow_tf32,
        source_sha256=pins([HERE/'parity_diagnostic_gpu.py',HERE/'teacher_gpu.py',BASE/'transport/recursion_samples_D_parent_ref.pt']))
    save(OUT/'parity_diagnostic.pt',dict(tokens=tokens,old=old,**payload));write(OUT/'parity_diagnostic.json',payload)
    print(json.dumps(payload),flush=True)

if __name__=='__main__':main()
