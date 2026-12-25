# Does Mamba's age-free kernel already prefer recent entries (temporal context, Howard & Kahana 2002)?
# Frozen Phase 5 joint reader; recorded depth-3 states on the 48 new roots (check0/check1). CPU only.
import numpy as np, torch, glob, json
from torch import nn
torch.set_num_threads(4)
R="artifacts/experiments/20261221_memory_runtime/run/"  # Codex's recorded depth-3 states, 48 new roots x 4 laws
sd=torch.load('artifacts/experiments/20261221_phase5/run/joint/final.pt',map_location='cpu',weights_only=False,mmap=True)['m']
n=nn.LayerNorm(256); q=nn.Linear(256,8); k=nn.Linear(256,8)
n.load_state_dict({'weight':sd['assoc.n.weight'],'bias':sd['assoc.n.bias']})
q.load_state_dict({'weight':sd['assoc.query.weight'],'bias':sd['assoc.query.bias']})
k.load_state_dict({'weight':sd['assoc.key.weight'],'bias':sd['assoc.key.bias']})
edges=np.array([5,10,20,50,100,200,500,1000,2100])
mass_k=np.zeros(len(edges)-1); mass_u=np.zeros(len(edges)-1)   # same-life read mass: kernel vs uniform over eligible
aff=np.zeros(len(edges)-1); cnt=np.zeros(len(edges)-1)
old_k=old_u=0.0; nq=0
other=[]   # affinity to another world's entries (baseline)
files=sorted(glob.glob(R+'check0_*.npz'))+sorted(glob.glob(R+'check1_*.npz'))
keys_all=[]
with torch.no_grad():
    for f in files:
        z=np.load(f); x=torch.from_numpy(z['x'].astype(np.float32)); life=torch.from_numpy(z['live']); first=torch.from_numpy(z['reset']); valid=torch.from_numpy(z['valid'])
        Q=q(n(x[:,:,0])).softmax(-1); K=k(n(x[:,:,1])).softmax(-1)
        K=torch.cat([torch.zeros_like(K[:,:1]),K[:,:-1]],1)      # row j's key = command state at j-1
        for b in range(x.shape[0]):
            L=int(valid[b].nonzero().max())+1
            Qb,Kb,lb,fb=Q[b,:L],K[b,:L],life[b,:L],first[b,:L]
            keys_all.append(Kb[~fb][::50])
            A=Qb@Kb.T                                            # [t, j]
            t=torch.arange(L)[:,None]; j=torch.arange(L)[None]
            age=t-j
            same=lb[:,None]==lb[None]; older=lb[:,None]>lb[None]
            elig=(((age>=5)&same)|older)&~fb[None]
            W=A*elig; Wn=W/W.sum(1,keepdim=True).clamp_min(1e-12)
            U=elig.float()/elig.sum(1,keepdim=True).clamp_min(1)
            rows=elig.any(1)&(torch.arange(L)>=600)               # queries with a long same-life or older history
            for i in range(len(edges)-1):
                m=same&(age>=edges[i])&(age<edges[i+1])&elig
                mass_k[i]+=float((Wn*m)[rows].sum()); mass_u[i]+=float((U*m)[rows].sum())
                aff[i]+=float((A*m).sum()); cnt[i]+=float(m.sum())
            old_k+=float((Wn*older)[rows].sum()); old_u+=float((U*older)[rows].sum()); nq+=int(rows.sum())
    Kall=torch.cat(keys_all)
    # baseline: each history's queries against keys pooled from all histories
    base=float((Q[0,:500]@Kall.T).mean())
out=dict(age_bins=[f'{a}-{b}' for a,b in zip(edges[:-1],edges[1:])],
         mean_affinity=(aff/np.maximum(cnt,1)).round(5).tolist(), pooled_affinity=round(base,5),
         kernel_mass_same_life=(mass_k/nq).round(4).tolist(), uniform_mass_same_life=(mass_u/nq).round(4).tolist(),
         kernel_mass_earlier_lives=round(old_k/nq,4), uniform_mass_earlier_lives=round(old_u/nq,4), queries=nq, histories=len(files)*4)
print(json.dumps(out,indent=1)); open("artifacts/experiments/20261221_memory_readings/recency_kernel.json","w").write(json.dumps(out,indent=1)+"\n")
