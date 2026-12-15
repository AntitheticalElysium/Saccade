"""Measure how much an actual new binding overwrites old view payloads."""
import json
import numpy as np
from .bank import codebook
from .train_arm import HERE, OUT, HIST, load
from saccade import model as M, train as T
import torch

def replay(path, book, gram, mem, store, optimize_peak=False):
    with np.load(path) as z:
        # These tapes capture hidden states during the native one-pass writer.
        # Omit the last, still-pending observations just as in diagnostic.py.
        pos=z['pos'][:-4];values=z['value'][:-4].astype('f');weights=z['weight'][:-4].astype('f')
    first,inv=np.unique(pos,axis=0,return_index=True,return_inverse=True)[1:]
    ids=np.argsort(np.argsort(first))[inv]
    with torch.no_grad():
        # Each column of the native read-in maps one value channel to an
        # additive denoiser feature; its trained gate acts after projection.
        injection=torch.cat([mem.gate[layer][:,None]*mem.read_in[layer].weight
                             for layer in range(store*mem.share,(store+1)*mem.share)])
        metric=(injection.T@injection).numpy()
        sorted_positions=pos[np.sort(first)]
        knorm=mem.feature(store,mem.location.phase(torch.as_tensor(sorted_positions))).square().sum(-1).numpy()
    keys=np.full(len(first),-1,int)
    used=np.zeros(len(book),bool);mass=np.zeros(len(first),'f')
    predicted=np.zeros((len(book),values.shape[-1]),'f')
    rows=[]
    for t,(slot,v,w) in enumerate(zip(ids,values,weights)):
        new=keys[slot]<0
        if new:
            start=slot//256*256
            if start==0:ix=slot
            else:
                available=np.flatnonzero(~used[start:min(start+256,len(book))])+start
                energy=((predicted[available]-v)**2).sum(-1)
                if optimize_peak:
                    # The alternative basis can use its own pair-specific overlap
                    # to optimize the exact same worst-disturbance objective.
                    energy*=np.abs(gram[np.ix_(available,keys[:slot])]).max(1)**2
                ix=available[energy.argmin()]
            keys[slot]=ix;used[ix]=True
        ix=keys[slot]
        mass[slot]+=w
        residual=(v-predicted[ix])*(w/mass[slot])
        if new and slot>=256:
            old=keys[:slot]
            strength=np.linalg.norm(residual)
            impacts=np.abs(gram[old,ix])*strength
            old_norm=np.linalg.norm(predicted[old],axis=1)
            shrink=mass[:slot]*knorm[:slot]/(mem.lam+mass[:slot]*knorm[:slot])
            channels=residual.reshape(-1,mem.c)
            projected=np.sqrt(max(0.,float(((channels@metric)*channels).sum())))
            injected=shrink*np.abs(gram[old,ix])*projected
            rows.append([slot,t,float(strength),float(impacts.max()),float(np.sqrt(np.mean(impacts**2))),
                         float((impacts/np.maximum(old_norm,1e-6)).max()),float(injected.max()),float(np.sqrt(np.mean(injected**2)))])
        # All reads share this linear update. Only directions with nonzero
        # overlap can change, including all future unallocated directions.
        predicted+=gram[:,ix,None]*residual
    return np.asarray(rows).reshape(-1,8)

def main():
    torch.set_num_threads(1)
    world=M.M0(T.load_cfg());world.load_state_dict(load(HIST/'native/weights.pt')['model'])
    mem=world.denoiser.place
    books={m:codebook(m,256,'cpu').numpy() for m in ('mub','balanced')}
    grams={m:b@b.T for m,b in books.items()};out={}
    for f in sorted((HERE.parent/'20261211_linear_capacity/run/payload').glob('stress_*.npz')):
        for m,book in books.items():
            out[f'{m}_{f.stem}']=replay(f,book,grams[m],mem,int(f.stem.rsplit('_',1)[1]))
    np.savez_compressed(OUT/'interference.npz',**out)
    episodes=sorted({k.split('_')[2] for k in out},key=int)
    # Each episode keeps all four stores and all insertion events together.
    stats={}
    for col,name in [(2,'new_write_residual_norm'),(3,'largest_old_read_change'),(4,'rms_old_read_change'),(5,'largest_fractional_old_read_change'),(6,'largest_injected_change'),(7,'rms_injected_change')]:
        totals=[]
        for m in books:
            totals.append(np.array([sum(out[f'{m}_stress_{e}_{s}'][:,col].sum() for s in range(4)) for e in episodes]))
        rng=np.random.default_rng(87591);boot=rng.integers(len(episodes),size=(5000,len(episodes)))
        a,b=totals;z=100*(a[boot].sum(1)/b[boot].sum(1)-1)
        stats[name]={'mub_vs_balanced_pct':float(100*(a.sum()/b.sum()-1)),'ci':np.quantile(z,[.025,.975]).tolist()}
    stats['write_events']=sum(len(v) for k,v in out.items() if k.startswith('mub_'))
    stats['episodes']=len(episodes);stats['stores']=4
    (OUT/'interference.json').write_text(json.dumps(stats,indent=2)+'\n');print(stats)
if __name__=='__main__':main()
