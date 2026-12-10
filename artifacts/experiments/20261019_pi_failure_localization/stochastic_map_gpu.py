"""Native, frozen FP32 map/action beliefs for diagnostic occupancy probabilities."""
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

@torch.no_grad()
def run():
    torch.set_num_threads(4);torch.manual_seed(20261018);config=BT.settings();assert torch.cuda.is_available()
    tape=load(OUTCOME/'train_tape.pt');ids=torch.where(tape['length']==15)[0];valid=np.load(BASE/'layouts_valid.npy')
    ids=ids[torch.from_numpy(valid[tape['row'][ids].numpy()].astype(bool))]
    labels=load(POOL/'labels.pt');m=json.loads((POOL/'manifest.json').read_text());tokens=np.memmap(POOL/'tokens.f16',dtype=np.float16,mode='r',shape=tuple(m['contract']['shape']))
    p=load(BASE/'panel.pt');bank=load(BASE/'snap_bank_readers.pt');rp=BASE/'learned_innovation/eval_u3000_h01/mob_heads.pt';real=load(rp)['heads']['real']
    sources=pins([*implementation(),Path(__file__),HERE/'STOCHASTIC_ACCESS_PROTOCOL.md',HERE/'STOCHASTIC_EXECUTION_AMENDMENT.md',OUTCOME/'train_tape.pt',BASE/'panel.pt',BASE/'layouts_valid.npy',POOL/'manifest.json',POOL/'labels.pt',BASE/'snap_bank_readers.pt',rp,Path(C.__file__)])
    for name in NAMES:
        source={**sources,**pins([CHECKPOINTS[name]])};path=OUT/f'map_features_{name}.pt'
        if path.exists():assert load(path)['source_sha256']==source;continue
        w=DV.load_world(*DV.WORLDS[name][:2]);before=digest(w);assert all(not x.training for x in w.modules())
        assert not any(isinstance(x,torch.nn.modules.batchnorm._BatchNorm) for x in w.modules())
        train=dict(belief=torch.empty(len(ids),63,256,dtype=torch.float16),action_belief=torch.empty(len(ids),256,dtype=torch.float16))
        start=time.time();causal=None;repeat=False
        for off in range(0,len(ids),32):
            ix=ids[off:off+32];xx=[];aa=[]
            for r,s in zip(tape['row'][ix].tolist(),tape['start'][ix].tolist()):xx.append(torch.from_numpy(np.array(tokens[r,s:s+15])));aa.append(labels['actions'][r,s:s+15])
            x=torch.stack(xx).float().cuda();fr=torch.cat([x,torch.zeros_like(x[:,:1])],1);ac=F.pad(torch.stack(aa).cuda(),(0,1))
            b,a=w.backbone_full(fr,ac);train['belief'][off:off+len(ix)]=b[:,14,:63].half().cpu();train['action_belief'][off:off+len(ix)]=a[:,14].half().cpu()
            if causal is None:
                bb,ba=w.backbone_full(fr,ac);assert torch.equal(b,bb) and torch.equal(a,ba);repeat=True
                altered=fr.clone();altered[:,15]=1.2345;bb,_=w.backbone_full(altered,ac);causal=float((b[:,14]-bb[:,14]).abs().max());assert causal==0
            if off%1024==0:print(json.dumps(dict(stage='map_train',name=name,done=off+len(ix),total=len(ids))),flush=True)
        dev=dict(belief=torch.empty(200,16,63,256,dtype=torch.float16),action_belief=torch.empty(200,16,256,dtype=torch.float16))
        M=1 if name=='D_parent_ref' else 8;native={r:torch.empty(200,M,16,63,3,dtype=torch.bool) for r in ('bank','real')};g=torch.Generator().manual_seed(2026101903);factor_check=None
        for i in range(0,200,8):
            n=min(8,200-i)
            for k in range(1,17):
                x=p['tokens'][i:i+n,k:k+15].float().cuda();fr=torch.cat([x,torch.zeros_like(x[:,:1])],1);ac=F.pad(p['actions'][i:i+n,k:k+15],(0,1)).cuda()
                b,a=w.backbone_full(fr,ac);dev['belief'][i:i+n,k-1]=b[:,14,:63].half().cpu();dev['action_belief'][i:i+n,k-1]=a[:,14].half().cpu()
                rr=fr[:,14:15].repeat_interleave(M,0);ra=ac[:,14:15].repeat_interleave(M,0);rb=b[:,14:15].repeat_interleave(M,0);rh=a[:,14:15].repeat_interleave(M,0)
                if M==1:nxt=F.layer_norm(w.reference(rr,ra,rb,rh),(192,))[:,0]
                else:
                    noise=DM.draw_noise((n*M,1),g)[0].cuda();gum=TM.draw_gumbel((n*M,1),g)[0].cuda()
                    nxt=w.complete(rr,ra,rb,rh,noise,gum)[0][:,0]
                decoded=C.decode(nxt.half().cpu().float().reshape(n,M,81,192),bank,real)
                for r in native:native[r][i:i+n,:,k-1]=decoded['mob'][r][...,:3]
                if factor_check is None:
                    ff=fr.repeat_interleave(M,0);fa=ac.repeat_interleave(M,0);fb=b.repeat_interleave(M,0);fh=a.repeat_interleave(M,0)
                    if M==1:full=F.layer_norm(w.reference(ff,fa,fb,fh),(192,))[:,14]
                    else:
                        fn=torch.zeros(n*M,16,81,8,device='cuda');fg=torch.zeros(n*M,16,81,5,device='cuda');fn[:,14:15]=noise;fg[:,14:15]=gum
                        full=w.complete(ff,fa,fb,fh,fn,fg)[0][:,14]
                    zz=C.decode(full.half().cpu().float().reshape(n,M,81,192),bank,real)
                    parity={r:torch.equal(zz['mob'][r],decoded['mob'][r]) for r in native};assert all(parity.values()),(name,'completion temporal factorization semantic mismatch')
                    factor_check=dict(max_tensor_difference=float((full-nxt).abs().max()),semantic_parity=parity)
            if i==0 or (i+n)%40==0:print(json.dumps(dict(stage='map_dev',name=name,done=i+n)),flush=True)
        assert before==digest(w) and sha(CHECKPOINTS[name])==source[str(CHECKPOINTS[name].relative_to(ROOT))]
        save(path,dict(complete=True,name=name,indices=ids,train=train,dev=dev,native_mob=native,completion_factorization=factor_check,precision='FP32/IEEE',native_repeat_bit_equal=repeat,causal_dummy_effect=causal,
            BN_modules=0,world_digest_before=before,world_digest_after=digest(w),source_sha256=source,seconds=time.time()-start))
        print(json.dumps(dict(stage='map_features_complete',name=name,seconds=round(time.time()-start,1))),flush=True)
        del w,b,a,train,dev;gc.collect();torch.cuda.empty_cache()

if __name__=='__main__':run()
