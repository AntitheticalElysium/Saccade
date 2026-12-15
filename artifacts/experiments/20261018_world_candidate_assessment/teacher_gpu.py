"""Frozen, native 15-frame teacher predictions on the existing recursion panel."""
import os
os.environ.setdefault('TRITON_F32_DEFAULT','ieee')
import gc,json,time,hashlib
import torch
from torch.nn import functional as F
from shared import ROOT,HERE,OUT,BASE,CORE,CHECKPOINTS,Readers,load,save,write,sha,pins,reader_inputs
import dv16 as DV
import direct_train as BT
import direct_model as DM
import transport_model as TM
from d4mj.train import autocast_context


def tensor_digest(w):
    h=hashlib.sha256()
    for k,v in sorted(w.state_dict().items()):
        x=v.detach().cpu().contiguous();h.update(k.encode());h.update(str(x.dtype).encode());h.update(x.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


@torch.no_grad()
def run():
    torch.set_num_threads(4);torch.manual_seed(20261018);assert torch.cuda.is_available()
    config=BT.settings();p=load(BASE/'panel.pt');reader=Readers();OUT.mkdir(parents=True,exist_ok=True)
    implementation=[HERE/'PROTOCOL.md',HERE/'shared.py',HERE/'teacher_gpu.py',*reader_inputs(),BASE/'panel.pt',
        ROOT/'artifacts/experiments/20261015_whiteboard/dv16.py',ROOT/'artifacts/experiments/20261015_whiteboard/pi_model.py',
        ROOT/'artifacts/experiments/20261012_oracle/paired_model.py',ROOT/'artifacts/experiments/20261012_oracle/direct_model.py',
        ROOT/'artifacts/experiments/20261012_oracle/transport_model.py',ROOT/'artifacts/experiments/20260927_levers/tworld.py',
        ROOT/'d4mj/mamba_recurrence.py',ROOT/'d4mj/train.py',DM.L.TW.S.CHECKPOINT]
    common=pins(implementation)
    for name in CORE:
        path=OUT/f'teacher_{name}.pt';ckpt=CHECKPOINTS[name]
        expected={**common,**pins([ckpt,BASE/f'transport/recursion_samples_{name}.pt'])}
        if path.exists():assert load(path)['source_sha256']==expected;continue
        # Preserve the historical no_grad + original requires_grad flags. Changing
        # either can select a different numerical inference path in this runtime.
        w=DV.load_world(*DV.WORLDS[name][:2])
        assert not w.training and not any(x.training for x in w.modules())
        bn=sum(isinstance(x,torch.nn.modules.batchnorm._BatchNorm) for x in w.modules());assert bn==0
        digest=tensor_digest(w);M=1 if name=='D_parent_ref' else 8;native=load(BASE/f'transport/recursion_samples_{name}.pt')
        mobs={k:torch.empty(200,M,16,63,3,dtype=torch.bool) for k in ('real','bank')};hud=torch.empty(200,M,16,4)
        g=torch.Generator().manual_seed(20261015);times=[];d1max=0.;d1equal=True;causal=None;begin=0;started=time.time()
        progress=OUT/f'teacher_{name}_progress.pt'
        if progress.exists():
            state=load(progress);assert state['source_sha256']==expected
            begin=state['done'];g.set_state(state['g']);times=state['times'];d1max=state['d1max'];d1equal=state['d1equal'];causal=state['causal']
            for key in mobs:mobs[key][:begin]=state['mob'][key]
            hud[:begin]=state['hud']
        torch.cuda.reset_peak_memory_stats()
        for i in range(begin,200,8):
            n=min(8,200-i);count=n*M
            for k in range(1,17):
                ctx=p['tokens'][i:i+n,k:k+15].float().repeat_interleave(M,0).cuda()
                fr=torch.cat([ctx,torch.zeros_like(ctx[:,:1])],1)
                ac=F.pad(p['actions'][i:i+n,k:k+15],(0,1)).repeat_interleave(M,0).cuda()
                if M>1:
                    noise=DM.draw_noise((count,16),g)[0].cuda();gum=TM.draw_gumbel((count,16),g)[0].cuda()
                torch.cuda.synchronize();tick=time.perf_counter()
                with autocast_context(config):
                    b,a=w.backbone_full(fr,ac)
                    if M==1:o=F.layer_norm(w.reference(fr,ac,b,a)[:,14].float(),(192,))
                    else:o=w.complete(fr,ac,b,a,noise,gum)[0][:,14].float()
                torch.cuda.synchronize();times.append(time.perf_counter()-tick)
                if i==0 and k==1 and causal is None:
                    changed=fr.clone();changed[:,15]=1.2345
                    with autocast_context(config):bb,aa=w.backbone_full(changed,ac)
                    causal=float((b[:,14].float()-bb[:,14].float()).abs().max());assert causal==0.,causal
                nxt=o.half().cpu().reshape(n,M,81,192)
                if k==1:
                    err=float((nxt.float()-native[i:i+n,:,0].float()).abs().max());d1max=max(d1max,err)
                    equal=torch.equal(nxt,native[i:i+n,:,0]);d1equal=d1equal and equal
                    assert equal,f'{name} depth1 cache mismatch at roots {i}:{i+n}, maxabs {err}'
                d=reader.decode(nxt.float())
                for key in mobs:mobs[key][i:i+n,:,k-1]=d['mob'][key]
                hud[i:i+n,:,k-1]=d['hud']
            save(progress,dict(done=i+n,mob={k:v[:i+n].clone() for k,v in mobs.items()},hud=hud[:i+n].clone(),
                g=g.get_state(),times=times,d1max=d1max,d1equal=d1equal,causal=causal,source_sha256=expected))
            if (i+n)%40==0 or i==0:print(json.dumps(dict(stage='teacher',name=name,done=i+n,total=200,seconds=round(time.time()-started,1))),flush=True)
        finish_digest=tensor_digest(w);assert digest==finish_digest;assert sha(ckpt)==expected[str(ckpt.relative_to(ROOT))]
        timing=dict(world_forward_seconds=sum(times),forward_calls=len(times),sequences_per_call=8*M,
            mean_call_seconds=sum(times)/len(times),peak_gpu_allocated_GiB=torch.cuda.max_memory_allocated()/2**30,
            wall_seconds=time.time()-started,scope='synchronized full16-row forward, observed inputs; excludes load, transfer and CPU decoding; not actor throughput')
        metadata=dict(model=name,stage='teacher',samples=M,source_sha256=expected,BN_modules=bn,
            depth1_recursive_bit_equal=d1equal,depth1_max_abs=d1max,causal_dummy_future_effect=causal,
            module_digest_before=digest,module_digest_after=finish_digest,timing=timing,
            torch_version=torch.__version__,GPU=torch.cuda.get_device_name())
        save(path,dict(mob=mobs,hud=hud,**metadata));write(OUT/f'teacher_{name}.json',metadata)
        print(json.dumps(dict(stage='teacher_complete',name=name,timing=timing,depth1_equal=d1equal)),flush=True)
        del w,b,a,o,ctx,fr,mobs,hud;gc.collect();torch.cuda.empty_cache()
    write(OUT/'teacher_complete.json',dict(complete=True,names=list(CORE),source_sha256=common))

if __name__=='__main__':run()
