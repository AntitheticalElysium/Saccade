"""Confirm the actual DO/NOOP successors retain the counter in both valid covering crops."""
import os
os.environ.setdefault('JAX_PLATFORMS','cpu')
import json
import numpy as np
import torch
from saccade import model as M, train as TR
from .evaluate import HERE, DEV, WORLDS, PRE, CH, fixations, pixel_read


@torch.no_grad()
def main():
    torch.set_num_threads(4)
    rows=json.loads((HERE/'branches.json').read_text())['rows']
    br=np.load(HERE/'branches.npz'); tpl=CH.templates(PRE.labels()); out={}
    for world,path in WORLDS.items():
        ck=torch.load(path,weights_only=False,map_location='cpu');cfg=ck['cfg']
        model=M.M0(cfg).to(DEV);model.load_state_dict(ck['model']);model.eval();del ck
        out[world]={}
        for ai,action in enumerate((5,0)):
            for kind in ('wood','drink'):
                idx=np.array([i for i,r in enumerate(rows) if r['kind']==kind]); rr=[rows[i] for i in idx]
                frames=torch.as_tensor(br['frames'][idx,ai],device=DEV)
                for f in ('rule','cover'):
                    fix=fixations(rr,f)
                    with TR.autocast(DEV,cfg):p=model.perception(frames,fix)
                    val=pixel_read(model,cfg,tpl,p.parts(),fix,rr)
                    out[world][f'{kind}/{action}/{f}']={'correct':float((val==br['values'][idx,ai]).mean()),
                         'n':len(idx),'values_read':val.tolist(),'truth':br['values'][idx,ai].tolist()}
        del model;torch.cuda.empty_cache()
    (HERE/'real_sensor_checks.json').write_text(json.dumps(out,indent=2))
    for w,d in out.items():print(w,{k:v['correct'] for k,v in d.items()},flush=True)


if __name__=='__main__':main()
