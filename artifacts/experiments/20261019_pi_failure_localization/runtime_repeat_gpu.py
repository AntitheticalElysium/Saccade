"""Test numerical repeatability and initialization/order sensitivity, no fitting."""
import os
os.environ.setdefault('TRITON_F32_DEFAULT','ieee')
from study import *
from torch.nn import functional as F
import dv16 as DV
import direct_train as BT
from d4mj.train import autocast_context

@torch.no_grad()
def run():
    torch.set_num_threads(4);torch.manual_seed(20261018);config=BT.settings();tape=load(OUTCOME/'train_tape.pt');labels=load(POOL/'labels.pt')
    m=json.loads((POOL/'manifest.json').read_text());tokens=np.memmap(POOL/'tokens.f16',dtype=np.float16,mode='r',shape=tuple(m['contract']['shape']))
    ids=torch.where(tape['length']==15)[0][:64];xx=[];aa=[]
    for r,s in zip(tape['row'][ids].tolist(),tape['start'][ids].tolist()):xx.append(torch.from_numpy(np.array(tokens[r,s:s+15])));aa.append(labels['actions'][r,s:s+15])
    x=torch.stack(xx).float().cuda();fr=torch.cat([x,torch.zeros_like(x[:,:1])],1);ac=F.pad(torch.stack(aa).cuda(),(0,1));w=DV.load_world(*DV.WORLDS['D_parent_ref'][:2])
    expected=torch.from_numpy(np.array(np.load(OUTCOME/'belief_D_parent_ref.npy',mmap_mode='r')[ids.numpy()]));before=digest(w);res=[]
    for case in ('plain0','plain1','embedding_check','plain2','after_allocation','plain3','noncontiguous_action','plain4'):
        if case=='embedding_check':
            with autocast_context(config):torch.equal(w.inputs(fr,ac),w.inputs(fr,ac))
        if case=='after_allocation':tmp=torch.ones(1<<24,device='cuda');del tmp
        act=F.pad(ac,(0,1))[:,:16] if case=='noncontiguous_action' else ac
        with autocast_context(config):b,a=w.backbone_full(fr,act)
        q=b[:,14].half().cpu();d=(q.float()-expected.float()).abs()
        res.append(dict(case=case,cache_equal=torch.equal(q,expected),max=float(d.max()),mean=float(d.mean()),sha=hashlib.sha256(q.numpy().tobytes()).hexdigest(),stride=list(act.stride())))
    out=dict(complete=True,rows=res,world_digest_before=before,world_digest_after=digest(w),torch=str(torch.__version__),flags=dict(autocast=str(config.runtime.precision),tf32=torch.backends.cuda.matmul.allow_tf32,cudnn_tf32=torch.backends.cudnn.allow_tf32,deterministic=torch.are_deterministic_algorithms_enabled()))
    write(OUT/'runtime_repeat.json',out);print(json.dumps(out,indent=2),flush=True)

if __name__=='__main__':run()
