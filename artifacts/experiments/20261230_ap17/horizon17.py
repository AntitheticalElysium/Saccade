"""Exploratory decomposition of the age effect seen on training data. No parameters or replay changes."""
from startup import *
import metrics17 as Q, selection17 as SEL, replay17 as R, score17 as S


def breakdown(update,case,eps):
    mode=case if case in S.MODE else "poor"
    rows=[]
    for i,e in enumerate(eps):
        x=R.fetch(update,case,e)
        assert tuple(x["source_swap"])!=(e.shard,e.slot)
        gt=S.calibration(e)[0]
        motion,_=S.path(e,mode)
        when=x["stamp"]
        earlier=(when[:,None]-x["lags"]).clip(min=0)
        y=Q.relative(gt[earlier],gt[when,None])
        odom=Q.relative(motion[earlier],motion[when,None])
        actual=x["extra"].astype(float)
        altered=x["reference_swap"].astype(float)
        diff,foreign=Q.errors(actual,y),Q.errors(altered,y)
        simple=Q.errors(odom,y)
        a=np.arctan2(actual[...,3],actual[...,2])
        b=np.arctan2(altered[...,3],altered[...,2])
        impact=dict(m=diff["m"],deg=diff["deg"],nll=diff["nll"],motion_m=simple["m"],motion_deg=simple["deg"],
                    error_vs_stay=diff["m"]-Q.norm(y[...,:2]),
                    swap_cost=foreign["m"]-diff["m"],swap_angle=foreign["deg"]-diff["deg"],
                    swap_nll=foreign["nll"]-diff["nll"],moved=Q.norm(actual[...,:2]-altered[...,:2]),
                    angle_change=np.degrees(np.abs(np.arctan2(np.sin(a-b),np.cos(a-b)))))
        result={}
        for j,lag in enumerate(x["lags"]):
            ok=when>=lag
            cross=when//64!=earlier[:,j]//64
            use={"all":ok}
            if (cross&ok).any() and (ok&~cross).any():
                use.update(inside=ok&~cross,across=ok&cross)
            for p,valid in use.items():
                for k,v in impact.items():
                    s=v[:,j][valid]
                    result[f"{lag}.{p}.{k}"]=(s.sum(),len(s))
        rows.append(result)
    compare=[(f"{lag}.gap.{k}",f"{lag}.across.{k}",f"{lag}.inside.{k}","minus")
             for lag in (4,8,12,16,24,32,48) for k in ("m","deg","nll")]
    return S.stats(rows,compare)


if __name__=="__main__":
    update=int(sys.argv[1])
    eps=SEL.selected(D.load_split(cfg17()))
    cases=sys.argv[2].split(",") if len(sys.argv)>2 else ("poor","off","moments","shuffle","clean")
    out={case:breakdown(update,case,eps) for case in cases}
    save(f"horizon_{update}",out)
    for lag in (1,2,4,8,12,16,24,32,48,64,128,256,512):
        print(lag,*(round(out["poor"][f"{lag}.{key}"]["mean"],4) if f"{lag}.{key}" in out["poor"] else None
                      for key in ("all.m","all.deg","all.motion_m","all.swap_cost","all.swap_nll","inside.m","across.m")))
