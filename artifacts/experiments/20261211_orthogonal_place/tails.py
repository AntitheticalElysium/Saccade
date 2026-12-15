"""Tail of actual denoised revisit errors on the same fixed, high-load requests."""
import json
import numpy as np
from .train_arm import OUT

def compare(file,ref):
    with np.load(file) as a,np.load(ref) as b:
        for k in ('episode','time','regular','load','n_archive'):np.testing.assert_array_equal(a[k],b[k])
        picked=a['regular']&(a['load']>256)&(a['n_archive']>0)
        episode=a['episode'][picked];label=np.unique(a['episode'])
        def scores(z):return ((.10*z['intact0_rgb_archive']+.55*z['intact4_rgb_archive'])/(.65*z['n_archive'].clip(1)))[picked]
        x,y=scores(a),scores(b)
    parts=[np.flatnonzero(episode==e) for e in label];boot=np.random.default_rng(84623).integers(len(label),size=(2000,len(label)))
    def est(v):
        # Fractional mass at the 90th percentile gives a true worst-decile mean.
        n=len(v);mass=n/10;nmax=int(np.ceil(mass));top=np.partition(v,n-nmax)[-nmax:]
        return (top.sum()-(nmax-mass)*top.min())/mass
    def run(ix):return 100*(est(x[ix])/est(y[ix])-1)
    deltas=[run(np.concatenate([parts[j] for j in group])) for group in boot]
    return dict(requests=len(x),episodes=len(np.unique(episode)),a=est(x),b=est(y),delta=100*(est(x)/est(y)-1),ci=np.quantile(deltas,[.025,.975]).tolist())

def main():
    ev=OUT/'eval';out={}
    for seed in (0,73034,94673):
        for m in ('mub_min','balanced_min','orthogonal'):
            for ref in ('ridge','balanced_min'):
                if ref==m:continue
                x=ev/f'{m}_{seed}_replicate.npz';y=ev/f'{ref}_{seed}_replicate.npz'
                if x.exists() and y.exists():out[f'{m}_vs_{ref}_{seed}']=compare(x,y)
    (OUT/'tails.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
