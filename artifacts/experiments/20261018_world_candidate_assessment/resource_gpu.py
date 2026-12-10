"""Resource-only B16/M1/H16 imagination measurement, no actor or learning."""
import os
os.environ.setdefault('TRITON_F32_DEFAULT','ieee')
import gc,time,json,statistics
import torch
from torch.nn import functional as F
from shared import ROOT,HERE,OUT,BASE,CORE,CHECKPOINTS,load,write,pins,sha
from teacher_gpu import tensor_digest
import dv16 as DV
import direct_train as BT
import direct_model as DM
import transport_model as TM
from d4mj.train import autocast_context

@torch.no_grad()
def run():
    torch.set_num_threads(4);torch.manual_seed(20261018);config=BT.settings();p=load(BASE/'panel.pt');results={}
    for name in CORE:
        kind,ckpt,_=DV.WORLDS[name];w=DV.load_world(kind,ckpt);before=tensor_digest(w)
        # First16 roots fixed independently of outcomes; GPU-resident real context.
        ctx=p['tokens'][:16,1:16].float().cuda();acts=p['actions'][:16].cuda()
        g=torch.Generator().manual_seed(2026101806);measure=[]
        for trial in range(4):
            hist=[ctx[:,j] for j in range(15)]
            if trial==1:torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize();tick=time.perf_counter()
            for k in range(1,17):
                fr=torch.stack(hist[-15:],1);fr=torch.cat([fr,torch.zeros_like(fr[:,:1])],1);ac=F.pad(acts[:,k:k+15],(0,1))
                with autocast_context(config):
                    b,a=w.backbone_full(fr,ac)
                    if kind=='paired':nxt=F.layer_norm(w.reference(fr,ac,b,a)[:,14].float(),(192,))
                    else:
                        noise=DM.draw_noise((16,16),g)[0].cuda();gum=TM.draw_gumbel((16,16),g)[0].cuda()
                        nxt=w.complete(fr,ac,b,a,noise,gum)[0][:,14].float()
                hist.append(nxt)
            torch.cuda.synchronize();elapsed=time.perf_counter()-tick
            if trial:measure.append(elapsed)
        assert before==tensor_digest(w)
        results[name]=dict(batch=16,samples_per_start=1,horizon=16,real_context=15,
            seconds_per_rollout_batch=measure,median_seconds=statistics.median(measure),
            mean_seconds=sum(measure)/len(measure),peak_gpu_allocated_GiB=torch.cuda.max_memory_allocated()/2**30,
            world_digest=before,checkpoint_sha256=sha(CHECKPOINTS[name]),
            scope='world-only warm self-fed rollout; includes native CPU RNG/transfers; excludes loading, encoder, policy/value/reward heads, backward and optimizer; not actor-training throughput')
        print(json.dumps(dict(name=name,**results[name])),flush=True)
        del w,b,a,nxt,hist,ctx,acts,fr;gc.collect();torch.cuda.empty_cache()
    sources=pins([HERE/'resource_gpu.py',HERE/'shared.py',HERE/'teacher_gpu.py',BASE/'panel.pt',*CHECKPOINTS.values()])
    write(OUT/'resources.json',dict(results=results,torch_version=torch.__version__,GPU=torch.cuda.get_device_name(),source_sha256=sources))

if __name__=='__main__':run()
