"""Independent Appendix-A/B verification and bounded-multiplicity adversaries."""
import itertools
import json
import numpy as np
from pathlib import Path
OUT=Path(__file__).parent/"run"

def field(q):
    s=q.bit_length()-1
    mod={2:0b111,3:0b1011,4:0b10011,5:0b100101,6:0b1000011}[s]
    def multiply(x,y):
        a=0
        while y:
            if y&1:a^=x
            y>>=1;x<<=1
            if x&q:x^=mod
        return a
    m=np.array([[multiply(x,y) for y in range(q)] for x in range(q)])
    def trace(x):
        t=0
        for _ in range(s):
            t^=x;x=m[x,x]
        assert t in (0,1)
        return t
    return m,np.array([trace(x) for x in range(q)])

def vocab(q,N):
    m,tr=field(q); a,b=np.indices((q,q)).reshape(2,-1)
    signs=[]
    for lam in range((N+q*q-1)//(q*q)):
        signs.extend(1-2*tr[m[lam,m[a,b]]^m[x,a]^m[y,b]] for x,y in zip(a,b))
    V=np.array(signs[:N],dtype=np.int16)
    # Store Gram times q as exact integers. The entries are 0, +/-1, q.
    dots=V@V.T
    assert np.all(dots%q==0)
    gram=(dots//q).astype(np.int8)
    assert np.all(np.diag(gram)==q) and np.max(np.abs(gram-np.eye(N,dtype=np.int8)*q))<=1
    return gram

def profiles(k):
    g=k@k.T
    return [u for u in np.unique(np.sort(np.round(g-np.eye(len(k)),13),axis=1),axis=0)]

def root(r):
    eye=np.eye(r)
    return np.array([(a-b)/np.sqrt(2) for i,a in enumerate(eye) for j,b in enumerate(eye) if i!=j])

def icosa():
    phi=(1+np.sqrt(5))/2
    return np.array([np.roll([0,a,b*phi],r) for r in range(3) for a,b in itertools.product((-1,1),repeat=2)])/np.sqrt(1+phi**2)

def worst(gram,q,rows):
    # Compress identical extreme advantage profiles. Conditional on a,b, all other
    # value assignments can be optimized by sorting. Zeros outside a key block
    # absorb all unused values, so only as many extremes as neighbours matter.
    n=len(gram);width=max(np.count_nonzero(r) for r in rows)
    spectra={}
    for a in range(n):
        delta=gram[a][None,:]-gram
        keep=np.arange(n)!=a
        rem=delta[keep][:,keep]
        rem.sort(axis=1)
        desc=np.column_stack((gram[a,keep],rem[:,:width],rem[:,-width:][:,::-1]))
        uniq,ix=np.unique(desc,axis=0,return_index=True)
        bs=np.flatnonzero(keep)
        for item,b in zip(uniq,bs[ix]):spectra.setdefault(tuple(item.tolist()),(a,int(b)))
    def minimize(positive,negative,lo,hi):
        return lo[:len(positive)]@positive + hi[:len(negative)]@negative
    best={"permutation":(1e3,None),"one_replacement":(1e3,None),"max_frequency_2":(1e3,None)}
    def update(key,value,witness):
        if value<best[key][0]:best[key]=(float(value),witness)
    for row_index,r in enumerate(rows):
        weights=r[r!=0]
        for spec,(a,b) in spectra.items():
            z=np.asarray(spec)/q;gap=1-z[0];lo=z[1:1+width];hi=z[width+1:]
            pos=np.sort(weights[weights>0])[::-1];neg=np.sort(weights[weights<0])
            common=minimize(pos,neg,lo,hi)
            update("permutation",gap+common,(row_index,a,b))
            # One arbitrary replacement, keeping the target value fixed. Set its
            # old key weight to zero, assign it any value including the target,
            # and sort the other distinct values.
            for j in np.unique(weights):
                p2,n2=(np.delete(pos,np.where(pos==j)[0][0]),neg) if j>0 else (pos,np.delete(neg,np.where(neg==j)[0][0]))
                extreme=min(lo[0],gap) if j>0 else max(hi[0],gap)
                update("one_replacement",gap+minimize(p2,n2,lo,hi)+j*extreme,(row_index,a,b,float(j)))
            # One copy of a is already used at the query; any other value has
            # capacity two. Fill the remaining distinct labelled slots greedily.
            low2=np.sort(np.r_[np.repeat(lo,2),gap])
            high2=np.sort(np.r_[np.repeat(hi,2),gap])[::-1]
            update("max_frequency_2",gap+minimize(pos,neg,low2,high2),(row_index,a,b))
    return {k:dict(gap=v,witness=w) for k,(v,w) in best.items()}

def brute_test():
    # A sparse row with two zero neighbours, compare every assignment, including a
    # two-use class. The score includes fixed-vocabulary rivals even when unused.
    vectors=np.array([[5,0],[0,5],[3,4],[-4,3],[4,-3]],dtype=np.int16)
    cases=[(4,vocab(4,6),[1,.37,-.61,.21,0,0]),
           (25,vectors@vectors.T,[1,.34,-.53,.19,-.15])]
    out=[]
    for q,G,weights in cases:
        n=len(G);w=np.asarray(weights)
        mins=dict.fromkeys(("permutation","one_replacement","max_frequency_2"),100)
        for y in itertools.product(range(n),repeat=n):
            freq=np.bincount(y,minlength=n)
            if max(freq)>2:continue
            scores=w@(G[np.array(y)].astype(float)/q);a=y[0];v=scores[a]-np.delete(scores,a).max()
            mins["max_frequency_2"]=min(mins["max_frequency_2"],v)
            if (freq==0).sum()<=1:mins["one_replacement"]=min(mins["one_replacement"],v)
            if freq.min()==1:mins["permutation"]=min(mins["permutation"],v)
        found=worst(G,q,[w[1:]])
        for k in mins:np.testing.assert_allclose(found[k]['gap'],mins[k],atol=1e-12)
        out.append(mins)
    return out

def incidence(q,k,slopes):
    m,_=field(q)
    blocks=q//k
    # Verify one complete block explicitly; other blocks have disjoint support.
    keys=np.zeros((q*slopes,k*q))
    for a,b in itertools.product(range(slopes),range(q)):
        keys[a*q+b, np.arange(k)*q+(m[a,:k]^b)]=1/np.sqrt(k)
    rows=profiles(keys)
    assert len(rows)==1 and sum(rows[0]>0)==k*(slopes-1)
    return blocks*q*slopes, rows

def main():
    OUT.mkdir(exist_ok=True)
    out={"brute":brute_test()}
    pent=np.column_stack((np.cos(2*np.pi*np.arange(5)/5),np.sin(2*np.pi*np.arange(5)/5)))
    ico=icosa()
    # Remove an antipodal pair, leaving five complete axes. The extra one-dimensional
    # block at d=256 contributes its own +/- pair.
    trimmed=np.delete(ico,[0,np.argmin(ico@ico[0])],axis=0)
    for d,n,rows,name in [(64,128,profiles(root(2)),"paper64"),(64,160,profiles(pent),"pentagon64"),
                           (256,768,profiles(root(3)),"paper256"),(256,852,profiles(trimmed)+profiles(root(2)),"icosa256")]:
        out[name]=dict(d=d,N=n,**worst(vocab(int(np.sqrt(d)),n),int(np.sqrt(d)),rows))
        print(name,out[name],flush=True)
    q,k,slopes=16,4,5
    n,rows=incidence(q,k,slopes)
    out["lines256"]=dict(d=q*q,N=n,**worst(vocab(q,n),q,rows))
    print("lines256",out["lines256"],flush=True)
    (OUT/"certificates.json").write_text(json.dumps(out,indent=2)+"\n")
if __name__=="__main__":main()
