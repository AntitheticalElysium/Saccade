"""Real-history and self-fed arms with identical current runtime and random tape."""
import os
os.environ.setdefault('TRITON_F32_DEFAULT','ieee')
import gc,json,time
import torch
from torch.nn import functional as F
from shared import ROOT,HERE,OUT,BASE,CORE,CHECKPOINTS,Readers,load,save,write,sha,pins,reader_inputs
from teacher_gpu import tensor_digest
import dv16 as DV
import direct_train as BT
import direct_model as DM
import transport_model as TM
from d4mj.train import autocast_context

@torch.no_grad()
def run():
    torch.set_num_threads(4);torch.manual_seed(20261018);assert torch.cuda.is_available()
    config=BT.settings();p=load(BASE/'panel.pt');reader=Readers()
    inputs=[HERE/'PROTOCOL.md',HERE/'MATCHED_EXECUTION_AMENDMENT.md',HERE/'shared.py',HERE/'matched_context_gpu.py',HERE/'teacher_gpu.py',
        *reader_inputs(),BASE/'panel.pt',ROOT/'artifacts/experiments/20261015_whiteboard/dv16.py',
        ROOT/'artifacts/experiments/20261015_whiteboard/pi_model.py',ROOT/'artifacts/experiments/20261012_oracle/paired_model.py',
        ROOT/'artifacts/experiments/20261012_oracle/direct_model.py',ROOT/'artifacts/experiments/20261012_oracle/transport_model.py',
        ROOT/'artifacts/experiments/20260927_levers/tworld.py',ROOT/'d4mj/mamba_recurrence.py',ROOT/'d4mj/train.py',DM.L.TW.S.CHECKPOINT]
    common=pins(inputs)
    for name in CORE:
        dest=OUT/f'matched_{name}.pt';source={**common,**pins([CHECKPOINTS[name],BASE/f'transport/recursion_samples_{name}.pt'])}
        if dest.exists():assert load(dest)['source_sha256']==source;continue
        kind,ckpt,_=DV.WORLDS[name];w=DV.load_world(kind,ckpt);assert not torch.is_grad_enabled()
        assert not any(x.training for x in w.modules());bn=sum(isinstance(x,torch.nn.modules.batchnorm._BatchNorm) for x in w.modules());assert bn==0
        before=tensor_digest(w);M=1 if name=='D_parent_ref' else 8;native=load(BASE/f'transport/recursion_samples_{name}.pt')
        arms={q:dict(mob={r:torch.empty(200,M,16,63,3,dtype=torch.bool) for r in ('real','bank')},hud=torch.empty(200,M,16,4)) for q in ('teacher','recursive')}
        g=torch.Generator().manual_seed(20261015);times={q:[] for q in arms};maxdiff=0.;mse=[];changes={'real':0,'bank':0};healthdiff=0.;same=True;causal=None
        start=time.time();begin=0;progress=OUT/f'matched_{name}_progress.pt'
        if progress.exists():
            st=load(progress);assert st['source_sha256']==source;begin=st['done'];g.set_state(st['g']);times=st['times']
            maxdiff=st['maxdiff'];mse=st['mse'];changes=st['changes'];healthdiff=st['healthdiff'];same=st['same'];causal=st['causal']
            for q in arms:
                arms[q]['hud'][:begin]=st['arms'][q]['hud']
                for r in arms[q]['mob']:arms[q]['mob'][r][:begin]=st['arms'][q]['mob'][r]
        torch.cuda.reset_peak_memory_stats()
        for i in range(begin,200,8):
            n=min(8,200-i);count=n*M
            first=p['tokens'][i:i+n,1:16].float().repeat_interleave(M,0)
            hist=[first[:,j] for j in range(15)]
            for k in range(1,17):
                ac=F.pad(p['actions'][i:i+n,k:k+15],(0,1)).repeat_interleave(M,0).cuda()
                if M>1:noise=DM.draw_noise((count,16),g)[0].cuda();gum=TM.draw_gumbel((count,16),g)[0].cuda()
                outputs={}
                for q in arms:
                    ctx=(p['tokens'][i:i+n,k:k+15].float().repeat_interleave(M,0) if q=='teacher' else torch.stack(hist[-15:],1)).cuda()
                    fr=torch.cat([ctx,torch.zeros_like(ctx[:,:1])],1)
                    torch.cuda.synchronize();tick=time.perf_counter()
                    with autocast_context(config):
                        b,a=w.backbone_full(fr,ac)
                        nxt=(F.layer_norm(w.reference(fr,ac,b,a)[:,14].float(),(192,)) if M==1 else w.complete(fr,ac,b,a,noise,gum)[0][:,14].float())
                    torch.cuda.synchronize();times[q].append(time.perf_counter()-tick)
                    if i==0 and k==1 and q=='teacher' and causal is None:
                        changed=fr.clone();changed[:,15]=1.2345
                        with autocast_context(config):bb,_=w.backbone_full(changed,ac)
                        causal=float((b[:,14].float()-bb[:,14].float()).abs().max());assert causal==0.
                    outputs[q]=nxt.cpu();z=reader.decode(nxt.half().cpu().float().reshape(n,M,81,192))
                    arms[q]['hud'][i:i+n,:,k-1]=z['hud']
                    for r in z['mob']:arms[q]['mob'][r][i:i+n,:,k-1]=z['mob'][r]
                if k==1:
                    assert torch.equal(outputs['teacher'],outputs['recursive']),f'{name} unmatched depth1'
                    now=outputs['recursive'].half().reshape(n,M,81,192);old=native[i:i+n,:,0]
                    diff=now.float()-old.float();maxdiff=max(maxdiff,float(diff.abs().max()));mse.extend(diff.square().flatten(1).mean(1).tolist());same=same and torch.equal(now,old)
                    da,db=reader.decode(now.float()),reader.decode(old.float())
                    for r in changes:changes[r]+=int((da['mob'][r]!=db['mob'][r]).sum())
                    healthdiff=max(healthdiff,float((da['hud'][...,0]-db['hud'][...,0]).abs().max()))
                hist.append(outputs['recursive'])
            save(progress,dict(done=i+n,arms={q:dict(mob={r:v[:i+n].clone() for r,v in arms[q]['mob'].items()},hud=arms[q]['hud'][:i+n].clone()) for q in arms},
                g=g.get_state(),times=times,maxdiff=maxdiff,mse=mse,changes=changes,healthdiff=healthdiff,same=same,causal=causal,source_sha256=source))
            if (i+n)%40==0 or i==0:print(json.dumps(dict(stage='matched',name=name,done=i+n,total=200,seconds=round(time.time()-start,1))),flush=True)
        after=tensor_digest(w);assert before==after;assert sha(CHECKPOINTS[name])==source[str(CHECKPOINTS[name].relative_to(ROOT))]
        meta=dict(model=name,samples=M,source_sha256=source,BN_modules=bn,depth1_teacher_recursive_bit_equal=True,
            causal_dummy_future_effect=causal,module_digest_before=before,module_digest_after=after,
            historical_depth1=dict(bit_equal=same,max_abs=maxdiff,MSE=sum(mse)/len(mse),mob_flags_changed=changes,health_max_abs=healthdiff),
            timing=dict(world_forward_seconds={q:sum(v) for q,v in times.items()},calls_per_arm=len(times['teacher']),
                sequences_per_call=8*M,peak_gpu_allocated_GiB=torch.cuda.max_memory_allocated()/2**30,wall_seconds=time.time()-start,
                scope='synchronized full forward; excludes transfer, CPU decoding, load; not actor throughput'),torch_version=torch.__version__)
        save(dest,dict(arms=arms,**meta));write(OUT/f'matched_{name}.json',meta)
        print(json.dumps(dict(stage='matched_complete',name=name,timing=meta['timing'],historical_depth1=meta['historical_depth1'])),flush=True)
        del w,arms,b,a,nxt,outputs,hist;gc.collect();torch.cuda.empty_cache()
    write(OUT/'matched_complete.json',dict(complete=True,names=list(CORE),source_sha256=common))

if __name__=='__main__':run()
