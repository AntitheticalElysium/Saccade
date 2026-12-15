"""Stream existing predictions into small semantic caches. CPU only."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import time,json
import torch
from shared import ROOT,HERE,OUT,BASE,ALL,CHECKPOINTS,Readers,load,save,write,sha,pins,targets,reader_inputs

def run():
    torch.set_num_threads(4);OUT.mkdir(parents=True,exist_ok=True);p,t=targets();reader=Readers()
    pp=reader.parity(p['tokens'][:2,15:17].float())
    rp=pins([HERE/'PROTOCOL.md',HERE/'shared.py',HERE/'extract_cpu.py',BASE/'panel.pt',BASE/'snap_visible.pt',*reader_inputs(),
        ROOT/'artifacts/experiments/20261012_oracle/direct_coherence.py',ROOT/'artifacts/experiments/20261015_whiteboard/decision_proxies.py'])
    real=reader.decode(p['tokens'][:,15:32].float())
    save(OUT/'targets.pt',dict(**t,decoded_real=real,source_sha256=rp,reader_parity=pp))
    write(OUT/'extraction_manifest.json',dict(roots=200,episodes=200,source_sha256=rp,reader_parity=pp))
    for name in ALL:
        dest=OUT/f'recursive_{name}.pt';src=BASE/f'transport/recursion_samples_{name}.pt'
        source=pins([src,CHECKPOINTS[name],*reader_inputs(),HERE/'shared.py',HERE/'extract_cpu.py'])
        if dest.exists():assert load(dest)['source_sha256']==source;continue
        start=time.time();x=load(src);assert list(x.shape[:1])+list(x.shape[2:])==[200,16,81,192]
        z={'real':[],'bank':[]};h=[]
        for i in range(0,200,4):
            d=reader.decode(x[i:i+4].float())
            for k in z:z[k].append(d['mob'][k])
            h.append(d['hud'])
        save(dest,dict(mob={k:torch.cat(v) for k,v in z.items()},hud=torch.cat(h),source_sha256=source,
            model=name,stage='recursive',samples=x.shape[1],elapsed_seconds=time.time()-start))
        print(json.dumps(dict(stage='decoded',name=name,seconds=round(time.time()-start,2))),flush=True)
    write(OUT/'extraction_complete.json',dict(complete=True,names=list(ALL),source_sha256=rp))

if __name__=='__main__':run()
