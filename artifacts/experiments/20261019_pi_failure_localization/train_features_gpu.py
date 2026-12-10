"""Recover action-token belief and emitted HUD; exact cached belief validation."""
import os
os.environ.setdefault('TRITON_F32_DEFAULT','ieee')
from study import *
import gc,time
from torch.nn import functional as F
import dv16 as DV
import direct_train as BT
import direct_model as DM
import transport_model as TM
from d4mj.train import autocast_context

@torch.no_grad()
def run():
    torch.set_num_threads(4);torch.manual_seed(20261018);config=BT.settings();assert torch.cuda.is_available()
    tape=load(OUTCOME/'train_tape.pt');labels=load(POOL/'labels.pt');manifest=json.loads((POOL/'manifest.json').read_text())
    tokens=np.memmap(POOL/'tokens.f16',dtype=np.float16,mode='r',shape=tuple(manifest['contract']['shape']))
    ids=torch.where(tape['length']==15)[0];N=len(ids)
    common=pins([*implementation(),Path(__file__),OUTCOME/'train_tape.pt',POOL/'labels.pt',POOL/'manifest.json'])
    for name in NAMES:
        dest=OUT/f'train_features_{name}.pt';meta=json.loads((OUTCOME/f'features_{name}.json').read_text())
        source={**common,**pins([CHECKPOINTS[name],OUTCOME/f'features_{name}.json'])}
        if dest.exists():assert load(dest)['source_sha256']==source;continue
        assert sha(OUTCOME/f'belief_{name}.npy')==meta['features_sha256']
        cached=np.load(OUTCOME/f'belief_{name}.npy',mmap_mode='r')
        world=DV.load_world(*DV.WORLDS[name][:2]);before=digest(world)
        assert all(not m.training for m in world.modules())
        assert not any(isinstance(m,torch.nn.modules.batchnorm._BatchNorm)for m in world.modules())
        ha=torch.empty(N,256,dtype=torch.float16);hud=torch.empty(N,18,192,dtype=torch.float16)
        start=time.time();causal=None
        for offset in range(0,N,64):
            ix=ids[offset:offset+64];fr=[];ac=[]
            for row,s in zip(tape['row'][ix].tolist(),tape['start'][ix].tolist()):
                fr.append(torch.from_numpy(np.array(tokens[row,s:s+15])))
                ac.append(labels['actions'][row,s:s+15])
            ctx=torch.stack(fr).float().cuda();fr=torch.cat([ctx,torch.zeros_like(ctx[:,:1])],1);ac=F.pad(torch.stack(ac),(0,1)).cuda()
            with autocast_context(config):
                b,a=world.backbone_full(fr,ac)
            expected=torch.from_numpy(np.array(cached[ix.numpy()]))
            if not torch.equal(b[:,14].half().cpu(),expected):
                d=(b[:,14].half().cpu().float()-expected.float()).abs()
                print(json.dumps(dict(rejected_before_reference=True,name=name,offset=offset,max=float(d.max()),mean=float(d.mean()),world_digest=before)),flush=True)
            assert torch.equal(b[:,14].half().cpu(),expected),(name,offset,'cached belief mismatch')
            with autocast_context(config):
                nxt=F.layer_norm(world.reference(fr,ac,b,a)[:,14].float(),(192,))
            assert torch.equal(b[:,14].half().cpu(),expected),(name,offset,'cached belief mismatch')
            ha[offset:offset+len(ix)]=a[:,14].half().cpu();hud[offset:offset+len(ix)]=nxt[:,63:].half().cpu()
            if causal is None:
                changed=fr.clone();changed[:,15]=1.2345
                with autocast_context(config):bb,_=world.backbone_full(changed,ac)
                causal=float((b[:,14].float()-bb[:,14].float()).abs().max());assert causal==0
                if name!='D_parent_ref':
                    g=torch.Generator().manual_seed(2026101901)
                    with autocast_context(config):
                        nnxt=world.complete(fr,ac,b,a,DM.draw_noise((len(ix),16),g)[0].cuda(),TM.draw_gumbel((len(ix),16),g)[0].cuda())[0][:,14]
                    assert torch.equal(nnxt[:,63:].half(),nxt[:,63:].half()),'chance changed TRAIN HUD'
            if offset%1024==0:print(json.dumps(dict(stage='train_features',name=name,done=offset+len(ix),total=N)),flush=True)
        assert digest(world)==before and sha(CHECKPOINTS[name])==source[str(CHECKPOINTS[name].relative_to(ROOT))]
        save(dest,dict(complete=True,name=name,indices=ids,action_belief=ha,emitted_hud=hud,cached_belief_bit_equal=True,
            HUD_reference_complete_parity=True,causal_dummy_effect=causal,world_digest_before=before,world_digest_after=digest(world),
            BN_modules=0,source_sha256=source,seconds=time.time()-start))
        print(json.dumps(dict(stage='train_features_complete',name=name,N=N,seconds=round(time.time()-start,1))),flush=True)
        del world,b,a,fr,ctx,nxt;gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':run()
