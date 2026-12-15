"""Fixed-native-prefix, latest-frame input intervention; frozen forward passes."""
import os
os.environ.setdefault('TRITON_F32_DEFAULT','ieee')
from study import *
import gc,time
from torch.nn import functional as F
import dv16 as DV
import direct_train as BT
import direct_model as DM
import transport_model as TM
import direct_coherence as C
import scroll
from d4mj.train import autocast_context

def decode(x,bank,real):
    z=C.decode(x,bank,real)
    return dict(hud=C._linear(bank['heads']['hud'],x[...,63:,:].flatten(-2),True),
                mob={k:v[...,:3] for k,v in z['mob'].items()})

@torch.no_grad()
def run():
    torch.set_num_threads(4);torch.manual_seed(20261018);config=BT.settings();assert torch.cuda.is_available()
    p=load(BASE/'panel.pt');bank=load(BASE/'snap_bank_readers.pt')
    rp=BASE/'learned_innovation/eval_u3000_h01/mob_heads.pt';real=load(rp)['heads']['real']
    common=pins([*implementation(),Path(__file__),BASE/'panel.pt',BASE/'snap_bank_readers.pt',rp,Path(C.__file__),Path(scroll.__file__)])
    for name in NAMES:
        src=BASE/f'transport/recursion_samples_{name}.pt';matched=MATCHED/f'matched_{name}.pt'
        source={**common,**pins([CHECKPOINTS[name],src,matched])};dest=OUT/f'feedback_{name}.pt'
        if dest.exists():assert load(dest)['source_sha256']==source;continue
        world=DV.load_world(*DV.WORLDS[name][:2]);before=digest(world)
        assert not torch.is_grad_enabled() and all(not m.training for m in world.modules())
        assert not any(isinstance(m,torch.nn.modules.batchnorm._BatchNorm) for m in world.modules())
        native=load(src);old=load(matched);M=native.shape[1];R=200;arms={}
        for q in ('native','latest_real','all_real'):
            arms[q]=dict(hud=torch.empty(R,M,16,16),mob={r:torch.empty(R,M,16,63,3,dtype=torch.bool) for r in ('real','bank')},shift=torch.empty(R,M,16,dtype=torch.long))
        features=dict(belief_hud=torch.empty(R,16,18,256,dtype=torch.float16),action_belief=torch.empty(R,16,256,dtype=torch.float16),emitted_hud=torch.empty(R,16,18,192,dtype=torch.float16))
        g=torch.Generator().manual_seed(20261015);begin=0;causal=None;progress=OUT/f'feedback_{name}_progress.pt';start=time.time()
        if progress.exists():
            st=load(progress);assert st['source_sha256']==source;begin=st['done'];g.set_state(st['g']);causal=st['causal']
            for q in arms:
                for k in ('hud','shift'):arms[q][k][:begin]=st['arms'][q][k]
                for r in ('real','bank'):arms[q]['mob'][r][:begin]=st['arms'][q]['mob'][r]
            for k in features:features[k][:begin]=st['features'][k]
        torch.cuda.reset_peak_memory_stats()
        for i in range(begin,R,8):
            n=min(8,R-i);count=n*M;first=p['tokens'][i:i+n,1:16].float().repeat_interleave(M,0)
            hist=[first[:,j] for j in range(15)]
            for k in range(1,17):
                ac=F.pad(p['actions'][i:i+n,k:k+15],(0,1)).repeat_interleave(M,0).cuda()
                if M>1:noise=DM.draw_noise((count,16),g)[0].cuda();gum=TM.draw_gumbel((count,16),g)[0].cuda()
                outputs={};native_ctx=torch.stack(hist[-15:],1)
                for q in arms:
                    if q=='native':ctx=native_ctx
                    elif q=='latest_real':
                        ctx=native_ctx.clone();ctx[:,-1]=p['tokens'][i:i+n,k+14].float().repeat_interleave(M,0)
                    else:ctx=p['tokens'][i:i+n,k:k+15].float().repeat_interleave(M,0)
                    fr=torch.cat([ctx.cuda(),torch.zeros_like(ctx[:,:1]).cuda()],1)
                    with autocast_context(config):
                        b,a=world.backbone_full(fr,ac)
                    # Keep the validated extraction stage outside output-head autocast caching.
                    b[:,14].half().cpu()
                    with autocast_context(config):
                        nxt=(F.layer_norm(world.reference(fr,ac,b,a)[:,14].float(),(192,)) if M==1 else world.complete(fr,ac,b,a,noise,gum)[0][:,14].float())
                    if causal is None:
                        altered=fr.clone();altered[:,15]=1.2345
                        with autocast_context(config):bb,_=world.backbone_full(altered,ac)
                        causal=float((b[:,14].float()-bb[:,14].float()).abs().max());assert causal==0
                    outputs[q]=nxt.cpu();rounded=outputs[q].half().reshape(n,M,81,192)
                    if q=='native':
                        assert torch.equal(rounded,native[i:i+n,:,k-1]),(name,i,k,'native trajectory parity',float((rounded.float()-native[i:i+n,:,k-1].float()).abs().max()))
                    z=decode(rounded.float(),bank,real)
                    arms[q]['hud'][i:i+n,:,k-1]=z['hud']
                    for r in ('real','bank'):arms[q]['mob'][r][i:i+n,:,k-1]=z['mob'][r]
                    previous=ctx[:,-1].half().float().reshape(n,M,81,192)
                    arms[q]['shift'][i:i+n,:,k-1]=scroll.estimate(previous,rounded.float())
                    if q=='all_real':
                        assert torch.equal(z['hud'][...,:4],old['arms']['teacher']['hud'][i:i+n,:,k-1]),(name,i,k,'fresh HUD parity')
                        for r in ('real','bank'):assert torch.equal(z['mob'][r],old['arms']['teacher']['mob'][r][i:i+n,:,k-1]),(name,i,k,r,'fresh mob parity')
                        hh=b[:,14,63:].half().cpu().reshape(n,M,18,256);aa=a[:,14].half().cpu().reshape(n,M,256)
                        assert torch.equal(hh,hh[:,:1].expand_as(hh)) and torch.equal(aa,aa[:,:1].expand_as(aa))
                        assert torch.equal(rounded[:,:,63:],rounded[:,:1,63:].expand_as(rounded[:,:,63:]))
                        features['belief_hud'][i:i+n,k-1]=hh[:,0];features['action_belief'][i:i+n,k-1]=aa[:,0]
                        features['emitted_hud'][i:i+n,k-1]=rounded[:,0,63:]
                if k==1:assert torch.equal(outputs['native'],outputs['latest_real']) and torch.equal(outputs['native'],outputs['all_real'])
                hist.append(outputs['native'])
            st_arms={q:dict(hud=v['hud'][:i+n].clone(),shift=v['shift'][:i+n].clone(),mob={r:z[:i+n].clone() for r,z in v['mob'].items()}) for q,v in arms.items()}
            save(progress,dict(done=i+n,arms=st_arms,features={k:v[:i+n].clone() for k,v in features.items()},g=g.get_state(),causal=causal,source_sha256=source))
            if i==0 or (i+n)%40==0:print(json.dumps(dict(stage='feedback',name=name,done=i+n,total=R,seconds=round(time.time()-start,1))),flush=True)
        assert digest(world)==before and sha(CHECKPOINTS[name])==source[str(CHECKPOINTS[name].relative_to(ROOT))]
        meta=dict(complete=True,name=name,M=M,BN_modules=0,native_all_depths_bit_equal=True,fresh_semantics_bit_equal=True,depth1_all_arms_bit_equal=True,causal_dummy_effect=causal,
            world_digest_before=before,world_digest_after=digest(world),source_sha256=source,seconds=time.time()-start,peak_GiB=torch.cuda.max_memory_allocated()/2**30,torch=str(torch.__version__))
        save(dest,dict(arms=arms,features=features,**meta));write(OUT/f'feedback_{name}.json',meta)
        print(json.dumps(dict(stage='feedback_complete',name=name,seconds=round(time.time()-start,1))),flush=True)
        del world,b,a,arms,features,st_arms;gc.collect();torch.cuda.empty_cache()

if __name__=='__main__':run()
