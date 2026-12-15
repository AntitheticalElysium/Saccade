"""Independently attain the 320-pair minimum in the actual dense outer-product state."""
import itertools
import json
import numpy as np
if __package__:
    from .certificate import field,OUT
else:
    from certificate import field,OUT


def main():
    OUT.mkdir(exist_ok=True)
    q,h,slopes=16,4,5
    mul,tr=field(q)
    x,y=np.indices((q,q)).reshape(2,-1)
    V=np.stack([1-2*tr[mul[lam,mul[x,y]]^mul[a,x]^mul[b,y]] for lam in (0,1)
                for a,b in zip(x,y)])[:320]/q
    keys=np.zeros((320,256))
    for row,(block,a,b) in enumerate(itertools.product(range(4),range(slopes),range(q))):
        keys[row,block*h*q+np.arange(h)*q+(mul[a,:h]^b)]=.5
    query=0;target=0;rival=4
    weights=keys@keys[query]
    scores=V@(V[target]-V[rival])
    neighbours=np.flatnonzero(weights==.25)
    assert len(neighbours)==16
    # One binding, at most twice each. Explicitly fill unused zero-weight
    # keys too, so the forward pass uses an actual N-entry memory.
    budget=np.repeat(np.arange(320),2)
    budget=np.delete(budget,np.where(budget==target)[0][0])
    slots=np.argsort(scores[budget],kind="stable")
    assignment=np.full(320,-1);assignment[query]=target
    assignment[neighbours]=budget[slots[:len(neighbours)]]
    rest=np.flatnonzero(assignment<0)
    assignment[rest]=budget[slots[len(neighbours):len(neighbours)+len(rest)]]
    maximum=int(np.bincount(assignment).max());assert maximum==2
    W=V[assignment].T@keys
    gap=float((W@keys[query])@(V[target]-V[rival]))
    assert gap==1/16
    normal=W.T@(V[target]-V[rival])
    perturb=-gap*normal/(normal@normal)
    assert abs((W@(keys[query]+perturb))@(V[target]-V[rival]))<1e-12
    # An explicit unattainable family for arbitrary reusable labels when keys
    # contain an antipodal pair. Any linear read makes the two margins sum to zero.
    rng=np.random.default_rng(487); k=rng.normal(size=6);v=rng.normal(size=(2,5))
    v/=np.linalg.norm(v,axis=1,keepdims=True); test=rng.normal(size=(5,6))
    values=[float((test@u)@(v[0]-v[1])) for u in (k,-k)]
    assert sum(values)==0
    # Check the original exchange proof's lower bound for d_k=2,3,5 and
    # d_v=2. Every permutation is tested at these small widths.
    simplex={}
    for d in (2,3,5):
        n=d+1
        gram=(np.eye(n)-np.ones((n,n))/n)*n/d
        target_v=np.c_[np.cos(2*np.pi*np.arange(n)/n),np.sin(2*np.pi*np.arange(n)/n)]
        err=0.
        for perm in itertools.permutations(range(n)):
            tgt=target_v[list(perm)]; read=gram@tgt
            err=max(err,float(np.max(np.abs(read/np.linalg.norm(read,axis=1,keepdims=True)-tgt))))
        simplex[d]=err
    (OUT/"witness.json").write_text(json.dumps(dict(q=q,width=256,n=320,query=query,target=target,rival=rival,neighbours=neighbours.tolist(),
                  labels=assignment.tolist(),maximum_frequency=maximum,gap=gap,
                  certified_cue_radius=gap/(np.sqrt(20)*np.sqrt(2+2/q)),
                  witness_tie_radius=float(np.linalg.norm(perturb)),simplex_all_permutations_max_error=simplex,
                  antipodal_margins=values),indent=2)+"\n")
    print(gap,maximum,simplex)
if __name__=="__main__":main()
