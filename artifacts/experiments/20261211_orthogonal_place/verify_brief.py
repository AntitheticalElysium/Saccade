"""Reproduce the empirical brief using only NumPy and its anonymous episode sums."""
from pathlib import Path
import numpy as np


def paired(a,b,seed,draws):
    rng=np.random.default_rng(seed)
    idx=rng.integers(len(a),size=(draws,len(a)))
    x=a[idx].sum(1);y=b[idx].sum(1);sample=100*(x[y>0]/y[y>0]-1)
    return [100*(a.sum()/b.sum()-1),*np.quantile(sample,[.025,.975])]


def main():
    with np.load(Path(__file__).with_name('episode_sums.npz')) as data:
        for key in sorted(data.files):
            a,b=data[key].T
            if key.startswith('write_native'):seed,draws=83445,5000
            elif key.startswith('write_'):seed,draws=87591,5000
            elif key.startswith('dream_'):seed,draws=33587,5000
            else:seed,draws=67332,3500
            print(f'{key:46s} {len(a):2d} episodes  %+.3f%%  [%+.3f, %+.3f]' % tuple(paired(a,b,seed,draws)))
if __name__=='__main__':main()
