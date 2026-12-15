"""Vary the null codebook while keeping the matched real write tapes unchanged."""
import json
import numpy as np
import torch
from saccade import model as M,train as T
from .bank import codebook
from .interference import replay
from .train_arm import HERE,OUT,HIST,load


def main():
    torch.set_num_threads(1);world=M.M0(T.load_cfg());world.load_state_dict(load(HIST/'native/weights.pt')['model'])
    mem=world.denoiser.place
    with np.load(OUT/'interference.npz') as base:
        reference=np.concatenate([base[k] for k in sorted(base.files) if k.startswith('mub_')])
    files=sorted((HERE.parent/'20261211_linear_capacity/run/payload').glob('stress_*.npz'))
    result={}
    for seed in (81431,77193,52031):
        book=codebook('balanced',256,'cpu',seed).numpy();gram=book@book.T
        samples=[replay(f,book,gram,mem,int(f.stem.rsplit('_',1)[1])) for f in files]
        joined=np.concatenate(samples)
        np.testing.assert_array_equal(reference[:,:2],joined[:,:2])
        result[seed]={name:100*(reference[:,col].sum()/joined[:,col].sum()-1) for name,col in
                      [('raw_peak',3),('raw_rms',4),('injected_peak',6),('injected_rms',7)]}
        print(seed,result[seed],flush=True)
        (OUT/'random_controls.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
