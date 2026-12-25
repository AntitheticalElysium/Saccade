# what the mean state of the first 1,260 steps says of each world's eight rules, by source (ridge, penalty chosen on the monitor worlds)
import numpy as np, sys; from pathlib import Path
O=Path.home()/'.cache/saccade_runs/20261223_mamba_write_depth'; G=[*range(24),*range(86,89),*range(89,95)]; S=Path('artifacts/craftax_persistent_v1/labels')
laws=np.concatenate([(lambda z:z['ep_laws'][z['ep_life']==0])(np.load(S/f'batch-{g:06d}.npz')) for g in G]).astype(float); names=list(np.load(S/'batch-000000.npz')['laws']); M={}
for g in G:
    z=np.load(O/f'x{g}.npz')
    for k in ('post3','post4','post5','post6','cmd3','cmd6'):
        x=z[k][:,:1260].astype(np.float32); x=(x-x.mean(-1,keepdims=True))/x.std(-1,keepdims=True); M.setdefault(k,[]).append(x.mean(1))
print(f"{'R2 on 144 new worlds':22s}"+' '.join(f'{n[:13]:>13s}' for n in names))
for k,v in M.items():
    X=np.concatenate(v).astype(float); X=(X-X[:576].mean(0))/X[:576].std(0).clip(1e-6); X=X.clip(-12,12); r=[]
    for j in range(8):
        y=laws[:,j]; m,s=y[:576].mean(),y[:576].std(); t=(y-m)/s; K=X[:576].T@X[:576]; best=None
        for l in (1,10,100,1000,1e4): w=np.linalg.solve(K+l*np.eye(256),X[:576].T@t[:576]); e=((X[576:648]@w-t[576:648])**2).mean(); best=min(best,(e,l)) if best else (e,l)
        w=np.linalg.solve(K+best[1]*np.eye(256),X[:576].T@t[:576]); p=X[648:]@w; r.append(1-((p-t[648:])**2).sum()/((t[648:]-t[648:].mean())**2).sum())
    print(f'{k:22s}'+' '.join(f'{q:13.2f}' for q in r))
