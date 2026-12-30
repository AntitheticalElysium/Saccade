"""Descriptive reading of frozen outputs only. Biases and spread in the actual reference axes."""
from objective_base import *
from comparison30 import read
import score17 as SC


def profile(arm):
    eps=SEL.selected(D.load_split(cfg17()))
    records=[]
    for e in eps:
        v=read(arm,2500,"poor",e)
        gt=SC.calibration(e)[0]
        date=v["stamp"]
        lags=v["lags"]
        src=(date[:,None]-lags).clip(min=0)
        y=MET.relative(gt[src],gt[date,None])
        x=v["extra"].astype(float)
        dp=x[...,:2]-y[...,:2]
        motion=MET.norm(y[...,:2])
        yaw=np.arctan2(x[...,3]*y[...,2]-y[...,3]*x[...,2],x[...,2]*y[...,2]+x[...,3]*y[...,3])
        arrays=dict(forward=dp[...,0],left=dp[...,1],rad=yaw,degrees=np.rad2deg(yaw),
                    forward_pred=x[...,0],forward_true=y[...,0],unmoved=motion<.05,
                    length=MET.norm(x[...,:2]),true_length=motion,sq=MET.norm(dp)**2,m=MET.norm(dp))
        row={}
        for j,n in enumerate(lags):
            ok=date>=n
            for key,a in arrays.items():
                z=a[ok,j]
                row[f"{n}.{key}"]=(z.sum(),len(z))
        records.append(row)
    report=SC.stats(records)
    for n in lags:
        mean=lambda key:report[f"{n}.{key}"]["mean"]
        v=(mean("forward")**2+mean("left")**2)/mean("sq")
        report[f"{n}.constant_bias_fraction"]=v
        print(arm,n,*[round(mean(k),4) for k in ("forward_true","forward","left","degrees","m")],round(v,4))
    return report


if __name__=="__main__":
    for arm in sys.argv[1:]:
        report("signed_"+arm,profile(arm))
