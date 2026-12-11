"""Can a single TRAIN-fitted whitening of the actual keys rescue the raw Hebbian writer?"""
import json
import numpy as np
import torch
from saccade import train as T,model as M,data as D
from .panel import OUT,CK
from .diagnostics import normalize, gap

@torch.no_grad()
def main():
    torch.set_num_threads(2);cfg=T.load_cfg();world=M.M0(cfg).eval()
    world.load_state_dict(torch.load(CK,map_location='cpu',weights_only=False,mmap=True)['model']);mem=world.denoiser.place
    train_pos=np.concatenate([D.position(cfg['memory']['sensor'],ep,np.arange(ep.T+1)) for ep in D.load_split(cfg)['train']])
    pos,counts=np.unique(train_pos,axis=0,return_counts=True)
    maps=[]
    for s in range(4):
        feat=mem.feature(s,mem.location.phase(torch.as_tensor(pos))).numpy().astype(float)
        trans={}
        for mode,w in [('frequency',counts),('distinct',np.ones(len(counts)))]:
            eig,U=np.linalg.eigh(feat.T@(feat*(w/w.sum())[:,None]))
            for tail in (1e-3,1e-5,1e-7):
                trans[f'{mode}_{tail:g}']=U/np.sqrt(np.maximum(eig,0)+tail*eig[-1])
        maps.append(trans)
    results=[]
    for file in sorted((OUT/'payload').glob('*.npz')):
        panel,e,store=file.stem.split('_');s=int(store)
        with np.load(file) as z:
            n=len(z['pos'])-mem.window
            p,ids=np.unique(z['pos'][:n],axis=0,return_inverse=True);weights=z['weight'][:n].astype(float)
            avg=np.zeros((len(p),z['value'].shape[1]));np.add.at(avg,ids,z['value'][:n].astype(float)*weights[:,None])
        means=avg/np.bincount(ids,weights=weights)[:,None]
        V=normalize(means);Gv=V@V.T;centre=means.mean(0)
        K=mem.feature(s,mem.location.phase(torch.as_tensor(p))).numpy().astype(float)
        row={}
        for name,W in {'original':None,**maps[s]}.items():
            k=normalize(K if W is None else K@W);g=k@k.T;score=g@Gv
            diag=np.diag(score);norm=np.maximum(np.sum(score*g,axis=1),1e-20)**.5
            centered=centre+g@(means-centre)
            row[name]=dict(top1=float(np.mean(gap(score)>0)),cos=float(np.mean(diag/norm)),
                           relative_unit_mse=float(np.mean(norm**2+1-2*diag)),
                           oracle_rescale_unit_rmse=float(np.mean(1-np.clip(diag/norm,0,1)**2)**.5),
                           centered_payload_relative_error=float(np.linalg.norm(centered-means)/np.linalg.norm(means)),
                           raw_payload_relative_error=float(np.linalg.norm(g@means-means)/np.linalg.norm(means)))
        results.append(dict(panel=panel,episode=int(e),store=s,methods=row))
    out={}
    for group in ('ordinary','stress'):
        part=[r for r in results if r['panel']==group]
        out[group]={k:{m:float(np.median([r['methods'][k][m] for r in part])) for m in part[0]['methods'][k]} for k in part[0]['methods']}
    (OUT/'whitening.json').write_text(json.dumps(dict(summary=out,per_case=results),indent=2)+'\n')
    for g in out:print(g,{k:round(v['top1'],3) for k,v in out[g].items()})
if __name__=='__main__':main()
