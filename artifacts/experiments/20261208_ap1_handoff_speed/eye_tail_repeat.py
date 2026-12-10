"""Reproducibility of unusually costly fixations on the second independent draw of the same episode."""
import numpy as np
import json
from .paired import OUT

def main():
    result={}
    for group in ("ending","natural"):
        z=[]
        for i in range(2):
            with np.load(OUT/f"eye_interventions_{group}_{i}.npz") as s:
                z.append(dict(s))
        valid=(z[0]["reward"]!=0)&~z[0]["end"]
        out={}
        for name in ("fixed80","learned","yoked"):
            ds=[(q[name]-q["uniform"])[:,:32] for q in z]
            by={}
            for side in (-1,1):
                a,b=[valid&(d*side>1) for d in ds]
                ix=a&b
                rows=[]
                for j,t in zip(*np.where(ix)):
                    rows.append(dict(episode=int(z[0]["episodes"][j]),t=int(t),reward=float(z[0]["reward"][j,t]),
                                     differences=[float(d[j,t]) for d in ds]))
                cond=np.r_[ds[0][b],ds[1][a]]
                by[str(side)]=dict(per_draw=[int(a.sum()),int(b.sum())],intersection=int(ix.sum()),union=int((a|b).sum()),
                                   opposite=int((a&(ds[1]*side< -1)).sum()+(b&(ds[0]*side< -1)).sum()),
                                   other_draw_mean=float(cond.mean()),other_draw_sign=float((cond*side>0).mean()),rows=rows)
            by["corr"]=float(np.corrcoef(ds[0][valid],ds[1][valid])[0,1])
            out[name]=by
        result[group]=out
    (OUT/"eye_tail_repeats.json").write_text(json.dumps(result,indent=2)+"\n")
    for cohort,out in result.items():
        q=out["learned"]
        print(cohort,q["corr"],{k:[q[k][v] for v in ("per_draw","intersection","union","other_draw_mean","other_draw_sign")] for k in ("-1","1")})


if __name__=="__main__":
    main()
