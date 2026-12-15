"""Compare per-insertion perturbations to the learned full-width ridge writer."""
import json
import numpy as np
from scipy.linalg.blas import dger,sger
import torch
from saccade import model as M,train as T
from .train_arm import HERE,OUT,HIST,load

@torch.no_grad()
def replay(path,mem,s):
    with np.load(path) as tape:
        pos=tape['pos'][:-mem.window];v=tape['value'][:-mem.window].astype('f');w=tape['weight'][:-mem.window]
    xy,first,inv=np.unique(pos,axis=0,return_index=True,return_inverse=True)
    order=first.argsort();ids=order.argsort()[inv]
    k=mem.feature(s,mem.location.phase(torch.as_tensor(xy[order]))).numpy()
    # Q = K P K.T gives the gain in each queried read per unit of residual.
    # Initialize and update Q in fp64 as in canonical streaming RLS.
    Q=np.asfortranarray(k.astype('d')@k.astype('d').T/mem.lam)
    prior=k@mem.stores[s].W2_0.T.numpy()
    Y=np.array(prior,order="F",copy=True)
    read=torch.cat([mem.gate[l][:,None]*mem.read_in[l].weight for l in range(s*mem.share,(s+1)*mem.share)])
    metric=(read.T@read).numpy()
    rows=[]
    for t,(i,value,weight) in enumerate(zip(ids,v,w)):
        c=Q[:,i].copy();denom=1/float(weight)+c[i];gain=c/denom
        diff=value-Y[i];channels=diff.reshape(-1,mem.c)
        if i>=256 and t==first[order[i]]:
            delta=float(np.sqrt(max(0.,((channels@metric)*channels).sum())))*np.abs(gain[:i])
            after_native=(1-gain[i])*diff
            after_mub=mem.lam*(value-prior[i])/(mem.lam+float(weight)*(k[i]@k[i]))
            norm=max(1.e-20,np.linalg.norm(value))
            rows.append([i,t,delta.max(),np.sqrt(np.mean(delta**2)),np.linalg.norm(after_native)/norm,np.linalg.norm(after_mub)/norm])
        Q=dger(-1/denom,c,c,a=Q,overwrite_a=1)
        Y=sger(1.,gain.astype('f'),diff,a=Y,overwrite_a=1)
    return np.asarray(rows).reshape(-1,6)

def main():
    torch.set_num_threads(1);world=M.M0(T.load_cfg());world.load_state_dict(load(HIST/'native/weights.pt')['model'])
    mem=world.denoiser.place;rows=[];raw={}
    with np.load(OUT/'interference.npz') as alt:
        for file in sorted((HERE.parent/'20261211_linear_capacity/run/payload').glob('stress_*.npz')):
            _,ep,s=file.stem.split('_')
            native=replay(file,mem,int(s));mub=alt[f'mub_{file.stem}']
            np.testing.assert_array_equal(mub[:,:2],native[:,:2])
            rows.extend([int(ep),*n[2:4],*m[6:],*n[4:6]] for n,m in zip(native,mub))
            raw[file.stem]=native
    np.savez_compressed(OUT/'native_damage.npz',**raw)
    a=np.array(rows);e=a[:,0].astype(int);bootstrap=np.random.default_rng(83445).integers(12,size=(5000,12))
    report={'events':len(a),'episodes':len(np.unique(e))}
    for col,name in ((1,'largest_injected_change'),(2,'rms_injected_change')):
        x=np.bincount(e,weights=a[:,col+2]);y=np.bincount(e,weights=a[:,col])
        dt=100*(x[bootstrap].sum(1)/y[bootstrap].sum(1)-1)
        report[name]=dict(mub_vs_native_pct=100*(x.sum()/y.sum()-1),ci=np.quantile(dt,[.025,.975]).tolist(),mub=x.sum()/len(a),native=y.sum()/len(a))
    report['new_value_relative_error']=dict(native=float(a[:,5].mean()),mub=float(a[:,6].mean()))
    (OUT/'native_damage.json').write_text(json.dumps(report,indent=2)+'\n');print(report)
if __name__=='__main__':main()
