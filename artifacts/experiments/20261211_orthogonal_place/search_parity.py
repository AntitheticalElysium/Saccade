"""Verify the fast candidate search on actual world writes, including near ties."""
import json
import numpy as np
import torch
from .bank import codebook
from .structured import device_factors,energy
from .train_arm import HERE,OUT

@torch.no_grad()
def main():
    torch.set_num_threads(2);device='cuda';book=codebook('mub',256,device);tables=device_factors(device)
    directory=HERE.parent/'20261211_linear_capacity/run/payload'
    metrics=dict(choices=0,same=0,max_relative_score_error=0.,max_fractional_excess_at_different_choice=0.)
    for episode in range(12):
        tapes=[]
        for store in range(4):
            with np.load(directory/f'stress_{episode}_{store}.npz') as data:tapes.append(dict(data))
        p=tapes[0]['pos'][:-4];v=torch.as_tensor(np.stack([z['value'][:-4] for z in tapes],1),device=device).float()
        w=torch.as_tensor(np.stack([z['weight'][:-4] for z in tapes],1),device=device).float()
        first,inv=np.unique(p,axis=0,return_index=True,return_inverse=True)[1:];ids=first.argsort().argsort()[inv]
        W=torch.zeros(4,256,v.shape[-1],device=device,dtype=torch.float16);mass=torch.zeros(4,len(first),device=device)
        mapping=torch.full((4,len(first)),-1,device=device,dtype=torch.long);used=torch.zeros(4,len(book),device=device,dtype=torch.bool)
        banks=torch.arange(4,device=device)
        for t,i in enumerate(ids):
            old=W.float()
            if i<256:
                chosen=torch.full((4,),int(i),device=device)
            elif t==first.min() or mapping[0,i]<0:
                group=i//256-1;lo=(group+1)*256;hi=min(len(book),lo+256);want=v[t].contiguous()
                dense=((book[lo:hi]@old-want[:,None])**2).sum(-1)
                fast=energy(W,want,tables[group])[:,:hi-lo]
                err=(fast-dense).abs()/dense.clamp_min(1e-12)
                metrics['max_relative_score_error']=max(metrics['max_relative_score_error'],float(err.max()))
                allocated=used[:,lo:hi]
                chosen=dense.masked_fill(allocated,torch.inf).argmin(1)
                hat=fast.masked_fill(allocated,torch.inf).argmin(1)
                metrics['choices']+=len(hat);metrics['same']+=int((chosen==hat).sum())
                penalty=(dense[banks,hat]-dense[banks,chosen])/dense[banks,chosen].clamp_min(1e-12)
                metrics['max_fractional_excess_at_different_choice']=max(metrics['max_fractional_excess_at_different_choice'],float(penalty.max()))
                chosen+=lo
            else:chosen=mapping[:,i]
            mapping[:,i]=chosen;used[banks,chosen]=True
            g=book[chosen];mass[:,i]+=w[t];eta=w[t]/mass[:,i]
            if i<256:
                W[:,i]=(old[:,i]+eta[:,None]*(v[t]-old[:,i])).half()
            else:
                residual=eta[:,None]*(v[t]-(g[:,None]@old)[:,0])
                W=torch.baddbmm(old,g[:,:,None],residual[:,None]).half()
        print(episode,metrics,flush=True)
    (OUT/'search_parity.json').write_text(json.dumps(metrics,indent=2)+'\n')
if __name__=='__main__':main()
