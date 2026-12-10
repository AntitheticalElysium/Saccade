"""Investigate rejected TRAIN feature reuse without changing historical caches."""
import os
os.environ.setdefault('TRITON_F32_DEFAULT','ieee')
from study import *
from torch.nn import functional as F
import dv16 as DV
import direct_train as BT
from d4mj.train import autocast_context

@torch.no_grad()
def run():
    torch.set_num_threads(4);torch.manual_seed(20261018);config=BT.settings()
    tape=load(OUTCOME/'train_tape.pt');labels=load(POOL/'labels.pt')
    manifest=json.loads((POOL/'manifest.json').read_text())
    tokens=np.memmap(POOL/'tokens.f16',dtype=np.float16,mode='r',shape=tuple(manifest['contract']['shape']))
    ix=torch.where(tape['length']==15)[0][:64];fs=[];acts=[]
    for r,s in zip(tape['row'][ix].tolist(),tape['start'][ix].tolist()):
        fs.append(torch.from_numpy(np.array(tokens[r,s:s+15])))
        acts.append(labels['actions'][r,s:s+15])
    ctx=torch.stack(fs).float().cuda();fr=torch.cat([ctx,torch.zeros_like(ctx[:,:1])],1)
    ac=F.pad(torch.stack(acts).cuda(),(0,1))
    cached=torch.from_numpy(np.array(np.load(OUTCOME/'belief_D_parent_ref.npy',mmap_mode='r')[ix.numpy()]))
    current=torch.from_numpy(np.array(np.load(OUTCOME/'current.npy',mmap_mode='r')[ix.numpy()]))
    w=DV.load_world(*DV.WORLDS['D_parent_ref'][:2]);before=digest(w)
    def compare(x,y):
        d=(x.float().cpu()-y.float().cpu()).abs()
        return dict(equal=torch.equal(x.cpu(),y.cpu()),max=float(d.max()),mean=float(d.mean()),different=int((d!=0).sum()),cosine=float(F.cosine_similarity(x.float().cpu().flatten(),y.float().cpu().flatten(),dim=0)))
    with autocast_context(config):b,a=w.backbone_full(fr,ac)
    q=b[:,14].half().cpu().clone()
    with autocast_context(config):nxt=F.layer_norm(w.reference(fr,ac,b,a)[:,14].float(),(192,))
    result=dict(dtype=str(b.dtype),torch=str(torch.__version__),cuda=torch.version.cuda,device=torch.cuda.get_device_name(),
        precision=torch.get_float32_matmul_precision(),tf32=torch.backends.cuda.matmul.allow_tf32,
        digest=before,cached_digest=json.loads((OUTCOME/'features_D_parent_ref.json').read_text())['module_digest'],
        input_current=compare(ctx[:,14].half(),current),cached=compare(q,cached),after_reference=compare(b[:,14].half(),q),
        module_files={n:sys.modules[n].__file__ for n in ('dv16','direct_train','direct_model','paired_model','tworld','spatial') if n in sys.modules})
    # Reproduce the original sequence-length warmup; execution caches must not be assumed inert.
    for L in range(8,15):
        ids=torch.where(tape['length']==L)[0][:64];xx=[];aa=[]
        for r,s in zip(tape['row'][ids].tolist(),tape['start'][ids].tolist()):
            xx.append(torch.from_numpy(np.array(tokens[r,s+15-L:s+15])));aa.append(labels['actions'][r,s+15-L:s+15])
        xx=torch.stack(xx).float().cuda();xx=torch.cat([xx,torch.zeros_like(xx[:,:1])],1);aa=F.pad(torch.stack(aa).cuda(),(0,1))
        with autocast_context(config):w.backbone_full(xx,aa)
    with autocast_context(config):bb,_=w.backbone_full(fr,ac)
    result['after_length_warmup']=compare(bb[:,14].half(),cached)
    import importlib.util
    sys.path.insert(0,str(ROOT/'artifacts/experiments/20261018_pi_outcome_evaluation'))
    spec=importlib.util.spec_from_file_location('original_features',ROOT/'artifacts/experiments/20261018_pi_outcome_evaluation/features_gpu.py')
    old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
    of,oa,_=old.frames_for(tape,ix,tokens,labels)
    result['original_function_inputs']=dict(frames=compare(fr,of),actions=compare(ac,oa),strides=[list(fr.stride()),list(of.stride()),list(ac.stride()),list(oa.stride())])
    with autocast_context(config):bc,_=w.backbone_full(of,oa)
    result['original_function']=compare(bc[:,14].half(),cached)
    result['repeat']=compare(bc[:,14].half(),q)
    # Compare the two attention execution paths explicitly; no model/source changes.
    torch.backends.mha.set_fastpath_enabled(False)
    with autocast_context(config):bd,_=w.backbone_full(fr,ac)
    result['fastpath_disabled']=compare(bd[:,14].half(),cached)
    torch.backends.mha.set_fastpath_enabled(True)
    result['world_unchanged']=before==digest(w)
    write(OUT/'parity_diagnostic.json',result);print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__':run()
