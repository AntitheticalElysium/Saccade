"""Causal load distribution at archived returns in the labeled corpus splits."""
import json
import numpy as np
from saccade import train as T,data as D
from .panel import OUT,OFF

def main():
    cfg=T.load_cfg(); splits=D.load_split(cfg);report={}
    for group,filename in (('train','s0_train_labels.npz'),('monitor','s0_train_labels.npz'),('dev','s0_dev_labels.npz')):
        with np.load(T.ROOT/cfg['memory']['sensor']/filename) as f:
            pos=f['s_pos'];index=dict(zip(zip(f['ep_shard'],f['ep_slot']),np.r_[0,np.cumsum(f['ep_T']+1)[:-1]]))
        hist=np.zeros(4097,np.int64);maxpose=[]
        for e in splits[group]:
            i=index[e.shard,e.slot];p=pos[i:i+e.T+1].astype(int);n=len(p)
            _,first=np.unique(p,axis=0,return_index=True);maxpose.append(len(first))
            eligible=first+cfg['memory']['window']+1
            load=np.bincount(eligible[eligible<n],minlength=n).cumsum()
            cells=p[:,None]+OFF
            ok=((cells>=0)&(cells<64)).all(-1)
            t=np.broadcast_to(np.arange(n)[:,None],ok.shape)[ok]
            ids=(cells[:,:,0]*64+cells[:,:,1])[ok]
            ix=np.argsort(ids,kind='stable');times=t[ix]
            reentry=(np.diff(times)>cfg['memory']['recent'])&(np.diff(ids[ix])==0)
            hist+=np.bincount(load[times[1:][reentry]],minlength=len(hist))
        report[group]=dict(episodes=len(maxpose),max_distinct=max(maxpose),revisits=int(hist.sum()),
            over={b:dict(episode_fraction=float((np.array(maxpose)>b).mean()),revisit_fraction=float(hist[b+1:].sum()/hist.sum()))
                  for b in (32,64,128,192,224,256,300,512,702)})
        print(group,report[group],flush=True)
    (OUT/'occupancy.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
