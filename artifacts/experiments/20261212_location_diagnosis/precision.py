"""Exercise the production route with the actual floating-point interface a robot would need."""
import json
import torch
from saccade import model as M,train as T
from .crossed import OUT
@torch.no_grad()
def main():
    torch.set_num_threads(2);cfg=T.load_cfg();w=M.M0(cfg);T.set_location(w,cfg);mem=w.denoiser.place
    N=28;t=torch.arange(N)[None];u=torch.ones_like(t);ok=u.bool()
    base=torch.stack([t[0]%5,t[0]*0],1)[None];result={}
    for name,p in [('integer',base),('integer_as_float',base.float()),('jitter',base.float()+torch.randn(base.shape,generator=torch.Generator().manual_seed(9014))*.001)]:
        h=torch.cat([u[...,None],t[...,None],p],2)
        try:
            supported,aligned=mem.route(h,u,t,p,ok);val=dict(support=int(supported.sum()),rows=0 if aligned is None else len(aligned.src))
        except (IndexError,RuntimeError,TypeError) as ex:val=dict(error=type(ex).__name__,message=str(ex))
        result[name]=val
    (OUT/'precision.json').write_text(json.dumps(result,indent=2)+'\n');print(result)
if __name__=='__main__':main()
