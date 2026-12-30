"""Compare the two routes into the trained head on exactly the same fixed dates."""
from startup import *
import metrics17 as J, selection17 as SEL, replay17 as R, score17 as S


def evidence():
    eps=SEL.selected(D.load_split(cfg17()))
    rows=[]
    for ep in eps:
        z=R.fetch(2500,"poor",ep)
        off=R.fetch(2500,"off",ep)
        dates,lags=z["stamp"],z["lags"]
        ref=dates[:,None]-lags[None]
        gt=S.calibration(ep)[0]
        y=J.relative(gt[ref.clip(min=0)],gt[dates,None])
        def err(x):
            return J.norm(x[...,:2]-y[...,:2])
        normal=err(z["extra"])
        effects={"silent":err(off["extra"])-normal,"swapped":err(z["reference_swap"])-normal}
        rows.append({f"{lag}.{name}":(v[ref[:,i]>=0,i].sum(),(ref[:,i]>=0).sum()) for name,v in effects.items() for i,lag in enumerate(lags)})
    out=S.stats(rows)
    save("channels",out)
    for lag in lags:
        print([int(lag),*[round(out[f"{lag}.{k}"][x],5) for k in ("silent","swapped") for x in ("mean","lo","hi")]])


if __name__=="__main__":
    evidence()
