"""Frozen TRAIN-belief extraction and real DEV successor encoding."""
import os
os.environ.setdefault('TRITON_F32_DEFAULT','ieee')
import argparse,gc,json,time
import numpy as np
import torch
from torch.nn import functional as F
from common import *
import dv16 as DV
import direct_train as BT
import direct_model as DM
import transport_model as TM
from d4mj.train import autocast_context

def frames_for(tape,indices,tokens,labels):
    lengths=tape['length'][indices];assert (lengths==lengths[0]).all();L=int(lengths[0]);fr=[];ac=[]
    for r,s in zip(tape['row'][indices].tolist(),tape['start'][indices].tolist()):
        begin=s+15-L
        fr.append(torch.from_numpy(np.array(tokens[r,begin:s+15])))
        ac.append(labels['actions'][r,begin:s+15])
    fr=torch.stack(fr).float().cuda();a=torch.stack(ac).cuda()
    return torch.cat([fr,torch.zeros_like(fr[:,:1])],1),F.pad(a,(0,1)),L

@torch.no_grad()
def smoke(config,tape,tokens,labels):
    ids=torch.where(tape['length']==15)[0][:1];fr,ac,L=frames_for(tape,ids,tokens,labels)
    world=DV.load_world(*DV.WORLDS['pi_s1'][:2]);before=digest(world)
    torch.cuda.reset_peak_memory_stats();g=torch.Generator().manual_seed(2026101809)
    # Max declared action/sample batch. All136 paths execute16 recursive steps.
    fr=fr.repeat_interleave(136,0);ac=ac.repeat_interleave(136,0)
    ac[:,14]=torch.arange(17,device='cuda').repeat_interleave(8)
    hist=[fr[:,j] for j in range(15)];tick=time.time();causal=None
    for k in range(16):
        ctx=torch.stack(hist[-15:],1);x=torch.cat([ctx,torch.zeros_like(ctx[:,:1])],1)
        with autocast_context(config):
            b,a=world.backbone_full(x,ac)
            noise=DM.draw_noise((136,16),g)[0].cuda();gum=TM.draw_gumbel((136,16),g)[0].cuda()
            nxt=world.complete(x,ac,b,a,noise,gum)[0][:,14].float()
        if k==0:
            changed=x.clone();changed[:,15]=1.2345
            with autocast_context(config):bb,_=world.backbone_full(changed,ac)
            causal=float((b[:,14].float()-bb[:,14].float()).abs().max());assert causal==0
        hist.append(nxt)
    torch.cuda.synchronize();elapsed=time.time()-tick;peak=torch.cuda.max_memory_allocated()/2**30
    assert digest(world)==before
    # Cloned native readout input identity under the explicitly FP16-rounded interface.
    torch.manual_seed(191);reader=OutcomeReader(config,world.readout.state_dict()).cuda().eval()
    state=hist[-1][:2].half().float();history=b[:2,14].half().float()
    with autocast_context(config):
        expected=world.agent(state,history);actual=reader.readout(torch.cat([state,history],-1))
    assert torch.equal(expected,actual)
    write(OUT/'smoke.json',dict(complete=True,max_batch=136,horizon=16,peak_gpu_allocated_GiB=peak,
        seconds=elapsed,causal_dummy_effect=causal,native_readout_clone_bit_equal=True,world_digest_unchanged=True,
        source_sha256=pins([HERE/'features_gpu.py',*implementation_inputs(),CHECKPOINTS['pi_s1']]),
        scope='frozen world and reader forward only; no reader fitting'))
    print(json.dumps(dict(stage='smoke_complete',seconds=elapsed,peak_GiB=peak)),flush=True)

@torch.no_grad()
def run(smoke_only=False):
    torch.set_num_threads(4);torch.manual_seed(20261018);config=BT.settings()
    tape=load(OUT/'train_tape.pt');labels=load(POOL/'labels.pt');manifest=json.loads((POOL/'manifest.json').read_text())
    tokens=np.memmap(POOL/'tokens.f16',dtype=np.float16,mode='r',shape=tuple(manifest['contract']['shape']))
    if smoke_only:return smoke(config,tape,tokens,labels)
    assert json.loads((OUT/'smoke.json').read_text())['complete']
    common=pins([HERE/'features_gpu.py',*implementation_inputs(),OUT/'train_tape.pt',OUT/'data_complete.json'])
    N=len(tape['row'])
    for name in NAMES:
        metadata=OUT/f'features_{name}.json';expected={**common,**pins([CHECKPOINTS[name]])}
        if metadata.exists():assert json.loads(metadata.read_text())['source_sha256']==expected;continue
        world=DV.load_world(*DV.WORLDS[name][:2]);before=digest(world)
        assert all(not m.training for m in world.modules());assert sum(isinstance(m,torch.nn.modules.batchnorm._BatchNorm) for m in world.modules())==0
        destination=OUT/f'belief_{name}.npy';features=np.lib.format.open_memmap(destination,mode='w+',dtype=np.float16,shape=(N,81,256))
        tick=time.time();done=0;torch.cuda.reset_peak_memory_stats();causal=None
        for L in range(8,16):
            allidx=torch.where(tape['length']==L)[0]
            for ix in allidx.split(64):
                fr,ac,_=frames_for(tape,ix,tokens,labels)
                with autocast_context(config):b,_=world.backbone_full(fr,ac)
                features[ix.numpy()]=b[:,L-1].half().cpu().numpy();done+=len(ix)
                if causal is None:
                    changed=fr.clone();changed[:,L]=1.2345
                    with autocast_context(config):bb,_=world.backbone_full(changed,ac)
                    causal=float((b[:,L-1].float()-bb[:,L-1].float()).abs().max());assert causal==0
            print(json.dumps(dict(stage='features',name=name,length=L,done=done,total=N,seconds=round(time.time()-tick,1))),flush=True)
        features.flush();del features
        assert before==digest(world) and sha(CHECKPOINTS[name])==expected[str(CHECKPOINTS[name].relative_to(ROOT))]
        write(metadata,dict(complete=True,name=name,N=N,source_sha256=expected,features_sha256=sha(destination),
            module_digest=before,module_unchanged=True,BN_modules=0,causal_dummy_effect=causal,
            seconds=time.time()-tick,peak_gpu_allocated_GiB=torch.cuda.max_memory_allocated()/2**30,
            feature_stage='FP16 rounded native history at the outgoing-action root; no actual successor input'))
        del world,b,fr,ac;gc.collect();torch.cuda.empty_cache()
    dest=OUT/'real_h1_tokens.pt'
    if not dest.exists():
        dev=load(OUT/'dev.pt');enc=DV.RS.Encoder()
        first=enc.recontext(enc.content(dev['roots'][0]['frames'])).half().cpu()
        assert torch.equal(first,dev['tokens'][0]),float((first.float()-dev['tokens'][0].float()).abs().max())
        before=digest(enc.enc);frames=dev['real_h1_frames'].flatten(0,1);result=[]
        for fr in frames.split(64):result.append(enc.recontext(enc.content(fr)).half().cpu())
        out=torch.cat(result).reshape(200,17,81,192);assert before==digest(enc.enc)
        save(dest,dict(tokens=out,root_cache_exact_first_root=True,encoder_digest=before,
            source_sha256={**common,**pins([OUT/'dev.pt',ROOT/'artifacts/experiments/20261015_whiteboard/recontext_stale.py'])}))
    write(OUT/'features_complete.json',dict(complete=True,names=list(NAMES),source_sha256=common))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--smoke',action='store_true');a=p.parse_args();run(a.smoke)
