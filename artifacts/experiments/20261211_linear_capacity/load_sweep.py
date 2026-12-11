"""Add real competing poses while holding every queried place, readout and target payload fixed."""
import json
import numpy as np
import torch
from .panel import CK,OUT
from .diagnostics import dual
from saccade import model as M,train as T

def main():
    torch.set_num_threads(2)
    m=M.M0(T.load_cfg());m.load_state_dict(torch.load(CK,map_location='cpu',mmap=True,weights_only=False)['model'])
    mem=m.denoiser.place
    basis=torch.load(OUT/'basis.pt',weights_only=True).numpy().astype(float)
    rows=[]
    for path in sorted((OUT/'payload').glob('stress_*.npz')):
        _,ep,s=path.stem.split('_');s=int(s)
        with np.load(path) as z:
            last=len(z['pos'])-mem.window
            pos,idx=np.unique(z['pos'][:last],axis=0,return_inverse=True)
            w=z['weight'][:last].astype(float);v=z['value'][:last].astype(float)
        with torch.no_grad():k=mem.feature(s,mem.location.phase(torch.as_tensor(pos))).numpy().astype(float)
        weights=np.bincount(idx,weights=w)
        y=np.zeros((len(pos),v.shape[-1]));np.add.at(y,idx,v*w[:,None]);y/=weights[:,None]
        order=np.random.default_rng(7113+int(ep)).permutation(len(pos))
        targets=order[:16];prior=mem.stores[s].W2_0.detach().numpy().astype(float)
        for width in (64,128,256):
            B=basis[s,:,:width];keys=k@B;W=prior@B
            for load in (32,64,96,128,192,256,len(order)):
                use=order[:load]
                est=dual(keys[use],y[use],weights[use],keys[targets],W,mem.lam)
                rel=np.linalg.norm(est-y[targets])/np.linalg.norm(y[targets])
                rows.append(dict(episode=int(ep),store=s,width=width,load=load,rel_error=float(rel)))
    (OUT/'nested_load.json').write_text(json.dumps(rows,indent=2)+'\n')
    for load in (32,64,96,128,192,256):
        print(load,[round(float(np.median([r["rel_error"] for r in rows if r["load"]==load and r["width"]==w])),5)
                    for w in (64,128,256)])
if __name__=='__main__':main()
