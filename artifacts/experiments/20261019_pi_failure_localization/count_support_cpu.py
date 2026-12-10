"""Measure the exact fixed-history count support using existing accepted caches."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
from study import *
def run():
    panel=load(BASE/'panel.pt');fan=load(DIAG/'simulator_fan.pt')['facts'];mob=fan['mob'].clone();mob[:,:,:,31]=False
    counts=mob.sum(-2).double();variance=counts.var(1,unbiased=False);out={};src=pins([Path(__file__),HERE/'COUNT_SUPPORT_PROTOCOL.md',BASE/'panel.pt',DIAG/'simulator_fan.pt'])
    for seed in (1,2):
        path=OUT/f'map_features_pi_s{seed}.pt';z=load(path);src.update(pins([path]));row={}
        for reader,x in z['native_mob'].items():
            c=x.sum(-2);span=c.amax(1)-c.amin(1);assert int(span.max())==0,(seed,reader,'native count-support mismatch')
            row[reader]=dict(contexts=c.shape[0]*c.shape[2],samples=c.shape[1],max_sample_count_span=int(span.max()),all_types_count_variance_zero=True)
        out[str(seed)]=row
    f={}
    for h in (1,4,8,16):
        f[str(h)]={name:dict(roots_with_count_variability=int((variance[:,h-1,j]>0).sum()),mean_conditional_count_variance=float(variance[:,h-1,j].mean()),
            roots_with_any_presence_variability=int(((counts[:,:,h-1,j]>0).any(1)&~(counts[:,:,h-1,j]>0).all(1)).sum())) for j,name in enumerate(('zombie','cow','skeleton'))}
    report=dict(complete=True,native_fixed_history=out,root_simulator_fans=f,independent_roots=200,exact_futures_per_root=32,source_sha256=src)
    write(OUT/'count_support.json',report);print(json.dumps(report),flush=True)
if __name__=='__main__':run()
