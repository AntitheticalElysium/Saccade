"""Let the random basis explicitly minimize its own worst damage to occupied views."""
import json
import numpy as np
import torch
from saccade import model as M,train as T
from .bank import codebook
from .interference import replay
from .train_arm import HERE,OUT,HIST,load


def main():
    torch.set_num_threads(1);world=M.M0(T.load_cfg());world.load_state_dict(load(HIST/'native/weights.pt')['model'])
    mem=world.denoiser.place;files=sorted((HERE.parent/'20261211_linear_capacity/run/payload').glob('stress_*.npz'))
    balanced=codebook('balanced',256,'cpu').numpy();gram=balanced@balanced.T
    cols=[];eps=[]
    with np.load(OUT/'interference.npz') as base:
        for file in files:
            a=base['mub_'+file.stem];normal=base['balanced_'+file.stem]
            peak=replay(file,balanced,gram,mem,int(file.stem.rsplit('_',1)[1]),optimize_peak=True)
            np.testing.assert_array_equal(a[:,:2],peak[:,:2])
            cols.append(np.stack([a.sum(0),peak.sum(0),normal.sum(0)]))
            eps.append(int(file.stem.split('_')[1]))
    data=np.stack([sum(c for c,e in zip(cols,eps) if e==i) for i in range(12)])
    boots=np.random.default_rng(87591).integers(12,size=(5000,12))
    out={}
    for key,i in [('raw_peak',3),('raw_rms',4),('readin_peak',6),('readin_rms',7)]:
        for name,j,k in [('mub_vs_optimized_random',0,1),('optimized_random_vs_random',1,2)]:
            x,y=data[:,j,i],data[:,k,i];d=100*(x[boots].sum(1)/y[boots].sum(1)-1)
            out[f'{key}_{name}']=dict(delta=100*(x.sum()/y.sum()-1),ci=np.quantile(d,[.025,.975]).tolist())
    (OUT/'peak_control.json').write_text(json.dumps(out,indent=2)+'\n');print(out)
if __name__=='__main__':main()
