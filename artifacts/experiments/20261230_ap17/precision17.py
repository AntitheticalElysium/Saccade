"""Descriptive stability of the same answer under a second matrix shape.
The primary and supplemental clocks coincide at dates 7,15,...,999.
The formulas, recorded histories, weights, and arithmetic type are identical.
"""
from startup import *
import score17 as S, metrics17 as J, selection17 as SEL, replay17 as R


def diff(a,b):
    x=np.arctan2(a[...,3],a[...,2])-np.arctan2(b[...,3],b[...,2])
    return np.abs(np.rad2deg(np.arctan2(np.sin(x),np.cos(x))))


def audit(update,case):
    eps=SEL.selected(D.load_split(cfg17()))
    rows=[]
    all_values=[]
    for i,e in enumerate(eps):
        a=R.fetch(update,case,e)
        t=np.isin(a["stamp"],SEL.DATES)
        assert np.array_equal(a["stamp"][t],SEL.DATES)
        # Restrict to fully available reference ages.
        idx=[np.flatnonzero(a["lags"]==lag)[0] for lag in SEL.TAGS[:-1]]
        q=a["extra"][t][:,idx].astype(float)
        p=a["ages"][:,:-1,1].astype(float)
        truth=S.baseline(e,"poor")[1][:,:-1]
        good=SEL.DATES[:,None]>=np.array(SEL.TAGS[:-1])[None]
        old=J.errors(p,truth)
        nxt=J.errors(q,truth)
        dp=J.norm(p[...,:2]-q[...,:2])
        angle=diff(p,q)
        k=np.expm1(p[...,7])
        # Natural parameters are identifiable even when angle is not.
        eta=J.norm(k[...,None]*p[...,2:4]-np.expm1(q[...,7:8])*q[...,2:4])
        late=good&(np.arange(len(idx))[None]==4)
        fields={}
        for key,mask in (("all",good),("close",good&(np.arange(len(idx))[None]<=1)),("256",late),
                         ("uncertain",good&(k<.1)),("sharper",good&(k>=1.)),
                         ("turn_over_45",good&(angle>45.))):
            data=dict(change_m=dp,change_deg=angle,change_eta=eta,concentration=k,
                      large_change=angle>45,absolute_nll_change=np.abs(old["nll"]-nxt["nll"]))
            for metric in ("nll","m","deg"):
                data[metric+"_change"]=nxt[metric]-old[metric]
            for c,z in data.items():
                values=z[mask]
                fields[key+"."+c]=(values.sum(),len(values))
        rows.append(fields)
        all_values.append(np.stack([dp[good],angle[good],k[good]],-1))
    data=np.concatenate(all_values)
    out=S.stats(rows)
    out["tail"]=dict(median=np.median(data,0),p99=np.quantile(data,.99,axis=0),max=data.max(0),
                     over45=int((data[:,1]>45).sum()),total=len(data),count_sharp_and_large=int(((data[:,1]>45)&(data[:,2]>=1)).sum()))
    return out


if __name__=="__main__":
    cases=("poor","off","shuffle","moments")
    results={k:audit(2500,k) for k in cases}
    print(results["poor"]["tail"])
    for k in cases:
        print(k,*(results[k]["256."+w]["mean"] for w in ("m_change","deg_change","nll_change","change_deg")))
    save("precision",results)
