"""Frozen older-history features with native last-15 time indices preserved."""
import os
os.environ.setdefault('TRITON_F32_DEFAULT','ieee')
from study import *
import gc,time,types
from contextlib import nullcontext
from torch.nn import functional as F
import dv16 as DV
import direct_train as BT
def autocast_context(config):return nullcontext()  # Matched FP32; see execution amendment.

def inputs_extended(w,s,a):
    assert getattr(w,'delta',None) is None and not hasattr(w,'noise_embed')
    if s.shape[1]<=16:return w.native_inputs_for_audit(s,a)
    t=s.shape[1];index=(torch.arange(t,device=s.device)-t+16).clamp(0,15)
    return torch.cat([w.action(a)[:,:,None],w.embed(s)],2)+w.space+w.time[index,None]

@torch.no_grad()
def run():
    torch.set_num_threads(4);torch.manual_seed(20261018);config=BT.settings();assert torch.cuda.is_available()
    tape=load(OUTCOME/'train_tape.pt');ids=torch.where(tape['length']==15)[0];labels=load(POOL/'labels.pt')
    m=json.loads((POOL/'manifest.json').read_text());tokens=np.memmap(POOL/'tokens.f16',dtype=np.float16,mode='r',shape=tuple(m['contract']['shape']))
    request=torch.randint(16,32,(len(ids),),generator=torch.Generator().manual_seed(2026101902));length=torch.minimum(request,tape['start'][ids]+15)
    panel=load(BASE/'panel.pt');sources=pins([*implementation(),Path(__file__),HERE/'LONG_HISTORY_PROTOCOL.md',HERE/'LONG_HISTORY_EXECUTION_AMENDMENT.md',OUTCOME/'train_tape.pt',BASE/'panel.pt',POOL/'manifest.json',POOL/'labels.pt'])
    for name in NAMES:
        path=OUT/f'long_history_{name}.pt';source={**sources,**pins([CHECKPOINTS[name],OUTCOME/f'belief_{name}.npy'])}
        if path.exists():assert load(path)['source_sha256']==source;continue
        world=DV.load_world(*DV.WORLDS[name][:2]);before=digest(world);original=world.inputs;start=time.time()
        assert all(not x.training for x in world.modules()) and not any(isinstance(x,torch.nn.modules.batchnorm._BatchNorm) for x in world.modules())
        # Exact native interface check with the historical batch shape/indices.
        xx=[];aa=[]
        for row,s in zip(tape['row'][ids[:64]].tolist(),tape['start'][ids[:64]].tolist()):
            xx.append(torch.from_numpy(np.array(tokens[row,s:s+15])));aa.append(labels['actions'][row,s:s+15])
        ctx=torch.stack(xx).float().cuda();fr=torch.cat([ctx,torch.zeros_like(ctx[:,:1])],1);ac=F.pad(torch.stack(aa).cuda(),(0,1))
        world.native_inputs_for_audit=original
        with autocast_context(config):base_b,_=world.backbone_full(fr,ac)
        cached=torch.from_numpy(np.array(np.load(OUTCOME/f'belief_{name}.npy',mmap_mode='r')[ids[:64].numpy()]))
        if not torch.equal(base_b[:,14].half().cpu(),cached):
            dd=(base_b[:,14].half().cpu().float()-cached.float()).abs()
            print(json.dumps(dict(historical_BF16_difference=name,max=float(dd.max()),mean=float(dd.mean()),digest=before,input_sha=hashlib.sha256(fr.half().cpu().numpy().tobytes()).hexdigest(),actions_sha=hashlib.sha256(ac.cpu().numpy().tobytes()).hexdigest(),
                grad=torch.is_grad_enabled(),inference=torch.is_inference_mode_enabled(),files={n:sys.modules[n].__file__ for n in ('dv16','direct_train','direct_model','tworld','spatial')},tf32=torch.backends.cuda.matmul.allow_tf32)),flush=True)
        historical_difference=dict(max=float((base_b[:,14].half().cpu().float()-cached.float()).abs().max()),mean=float((base_b[:,14].half().cpu().float()-cached.float()).abs().mean()))
        with autocast_context(config):assert torch.equal(original(fr,ac),inputs_extended(world,fr,ac))
        world.inputs=types.MethodType(inputs_extended,world)
        with autocast_context(config):b,a=world.backbone_full(fr,ac)
        assert torch.equal(b,base_b),(name,'FP32 delegated native parity')
        train={q:dict(belief_hud=torch.empty(len(ids),18,256,dtype=torch.float16),action_belief=torch.empty(len(ids),256,dtype=torch.float16)) for q in ('short','long','repeat_prefix')}
        causal=None
        for L in range(15,32):
            which=torch.where(length==L)[0]
            for loc in which.split(32):
                ix=ids[loc];ctx=[];ac=[]
                for row,s in zip(tape['row'][ix].tolist(),tape['start'][ix].tolist()):
                    end=s+15;ctx.append(torch.from_numpy(np.array(tokens[row,end-L:end])));ac.append(labels['actions'][row,end-L:end])
                ctx=torch.stack(ctx).float().cuda();ac=F.pad(torch.stack(ac).cuda(),(0,1))
                for q in train:
                    x=ctx.clone()
                    acts=ac
                    if q=='short':x=x[:,-15:];acts=F.pad(ac[:,-16:-1],(0,1)).contiguous()
                    if q=='repeat_prefix' and L>15:x[:,:L-15]=x[:,L-15:L-14]
                    use=x.shape[1]
                    fr=torch.cat([x,torch.zeros_like(x[:,:1])],1)
                    with autocast_context(config):b,a=world.backbone_full(fr,acts)
                    train[q]['belief_hud'][loc]=b[:,use-1,63:].half().cpu();train[q]['action_belief'][loc]=a[:,use-1].half().cpu()
                    if causal is None:
                        altered=fr.clone();altered[:,use]=1.2345
                        with autocast_context(config):bb,_=world.backbone_full(altered,acts)
                        causal=float((b[:,use-1].float()-bb[:,use-1].float()).abs().max());assert causal==0
            print(json.dumps(dict(stage='long_train_features',name=name,length=L,done=int((length<=L).sum()))),flush=True)
        dev={q:dict(belief_hud=torch.empty(200,16,18,256,dtype=torch.float16),action_belief=torch.empty(200,16,256,dtype=torch.float16)) for q in train}
        M=1
        for i in range(0,200,8):
            n=min(8,200-i)
            for k in range(1,17):
                L=k+15;ctx=panel['tokens'][i:i+n,:L].float().repeat_interleave(M,0).cuda();ac=F.pad(panel['actions'][i:i+n,:L],(0,1)).repeat_interleave(M,0).cuda()
                for q in dev:
                    x=ctx.clone()
                    acts=ac
                    if q=='short':x=x[:,-15:];acts=F.pad(ac[:,-16:-1],(0,1)).contiguous()
                    if q=='repeat_prefix':x[:,:L-15]=x[:,L-15:L-14]
                    use=x.shape[1]
                    fr=torch.cat([x,torch.zeros_like(x[:,:1])],1)
                    with autocast_context(config):b,a=world.backbone_full(fr,acts)
                    bh=b[:,use-1,63:].half().cpu().reshape(n,M,18,256);ah=a[:,use-1].half().cpu().reshape(n,M,256)
                    assert torch.equal(bh,bh[:,:1].expand_as(bh)) and torch.equal(ah,ah[:,:1].expand_as(ah))
                    dev[q]['belief_hud'][i:i+n,k-1]=bh[:,0];dev[q]['action_belief'][i:i+n,k-1]=ah[:,0]
                if k==1 and i==0:
                    # 15-frame native suffix with the same repeated batch shape.
                    x=ctx[:,-15:];fr=torch.cat([x,torch.zeros_like(x[:,:1])],1);aa=ac[:,-16:].contiguous()
                    ox=panel['tokens'][i:i+n,1:16].float().repeat_interleave(M,0).cuda();of=torch.cat([ox,torch.zeros_like(ox[:,:1])],1)
                    oa=F.pad(panel['actions'][i:i+n,1:16],(0,1)).repeat_interleave(M,0).cuda()
                    assert torch.equal(fr,of) and torch.equal(aa,oa)
                    with autocast_context(config):bb,ba=world.backbone_full(fr,aa)
                    now=bb[:,14,63:].half().cpu().reshape(n,M,18,256)[:,0];ex=dev['short']['belief_hud'][i:i+n,0]
                    if not torch.equal(now,ex):
                        print(json.dumps(dict(rejected_dev_native=True,name=name,max=float((now.float()-ex.float()).abs().max()),mean=float((now.float()-ex.float()).abs().mean()),digest_unchanged=before==digest(world),action_stride=list(aa.stride()))),flush=True)
                    assert torch.equal(now,ex)
                    assert torch.equal(ba[:,14].half().cpu().reshape(n,M,256)[:,0],dev['short']['action_belief'][i:i+n,0])
            if i==0 or (i+n)%40==0:print(json.dumps(dict(stage='long_dev_features',name=name,done=i+n)),flush=True)
        assert before==digest(world);world.inputs=original
        save(path,dict(complete=True,name=name,indices=ids,request=request,train_length=length,train=train,dev=dev,native_inputs_and_beliefs_bit_equal=True,
            causal_dummy_effect=causal,BN_modules=0,precision='FP32/IEEE; matched fresh short baseline',historical_BF16_feature_difference=historical_difference,
            world_digest_before=before,world_digest_after=digest(world),source_sha256=source,seconds=time.time()-start))
        print(json.dumps(dict(stage='long_history_complete',name=name,seconds=round(time.time()-start,1))),flush=True)
        del world,b,a,train,dev;gc.collect();torch.cuda.empty_cache()

if __name__=='__main__':run()
