"""Cache-only R58 conditioning check. Extend ridge grid because FIT CV reached
the smallest tested lambda. All selection is grouped within FIT; no BN changes.
Compare FP32 and FP16 state storage and a wider FIT-only regularization grid.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['EVAL_DEVICE']='cpu'
import json
from pathlib import Path
import sys
import torch
from torch.nn import functional as F

sys.path.insert(0,str(Path(__file__).resolve().parent))
import calibration_cpu as C
from d4mj.lewm import LeWMProjector


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    cache=torch.load(C.OUT/'tokens_cache.pt',map_location='cpu',weights_only=False,mmap=True)
    stat=torch.load(C.OUT/'train_statistics.pt',map_location='cpu',weights_only=False)
    ck=torch.load(C.CK,map_location='cpu',weights_only=False,mmap=True)
    proj=LeWMProjector(192,C.load_recipe(C.ROOT/'d4mj/recipes/lewm_mamba_raw.json').encoder).eval()
    proj.load_state_dict(ck['patch_proj'])
    bn=proj[1]
    def norm(h,m):return (h-m['mean'])/(m['var']+bn.eps).sqrt()*bn.weight+bn.bias
    def features(part,name,quant):
        d=cache[part];out=[]
        for i in range(0,len(d['tokens']),32):
            t=d['tokens'][i:i+32]
            h=proj[0](t)
            if name=='train_brightness':
                bins=torch.bucketize(d['brightness'][i:i+32],stat['brightness_boundaries'])
                u=torch.empty_like(h)
                for b in range(3):u[bins==b]=norm(h[bins==b],stat['stats'][f'bright{b}'])
            elif name=='train_early128':u=norm(h,stat['stats']['early128'])
            else:u=norm(h,stat['saved'])
            z=proj[3](F.gelu(u))
            out.append((z.half().float() if quant else z)[:,:63].reshape(-1,192))
        return torch.cat(out)
    yf=(cache['fit']['vis'][:,1071:1512].reshape(-1,63,7)[...,:2]>0).reshape(-1,2)
    yt=(cache['test']['vis'][:,1071:1512].reshape(-1,63,7)[...,:2]>0).reshape(-1,2)
    groups=cache['fit']['episode'].repeat_interleave(63)
    C.LAMBDAS=(0.,1e-12,1e-10,1e-9,1e-8,1e-7,1e-6,1e-5,1e-4,1e-3,1e-2,1e-1)
    result={'protocol':__doc__,'script_sha256':C.digest(Path(__file__)),'lambda_grid':C.LAMBDAS,'variants':{}}
    for name,quant in [('saved',False),('saved',True),('train_early128',True),('train_brightness',True)]:
        key=name+('_fp16' if quant else '_fp32')
        xf,xt=features('fit',name,quant),features('test',name,quant)
        result['variants'][key]=C.probes(xf,xt,yf,yt,groups)
        centered=xf.double()-xf.double().mean(0)
        ev=torch.linalg.eigvalsh(centered.T@centered/len(centered))
        result['variants'][key]['covariance_eigenvalues']={'min':float(ev.min()),'max':float(ev.max()),'condition':float(ev.max()/ev.min())}
        print(key,json.dumps(result['variants'][key]),flush=True)
        (C.OUT/'conditioning.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':main()
