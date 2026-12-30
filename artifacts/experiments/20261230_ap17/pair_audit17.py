"""Post hoc check. Does a putative reduction in paired distance error identify the right pair?
Uses only the saved primary answers. No refit, model edit or additional agent exposure.
"""
from startup import *
import selection17 as SEL, replay17 as R, metrics17 as J, score17 as S


def examine(arm,eps):
    totals=[]
    for ep in eps:
        p=SEL.slices(ep)
        trained=R.fetch(2500,arm,ep)["pair"]
        d=J.distance(p["local"][:,None],trained[:,:,:,1])
        y=p["points"]
        a,b=d[:,0],d[:,2]
        ea,eb=np.abs(y-a),np.abs(y-b)
        aligned=ea-eb
        # Exact change identity: |y-a|-|y-b|=(b-a)+2*[(a-y)+ - (b-y)+].
        over=2*(np.maximum(a-y,0.)-np.maximum(b-y,0.))
        assert np.allclose(aligned,(b-a)+over,atol=1.e-6)
        # Score estimates against every other eligible *different* object pair in
        # this maze, then average within the original case before maze resampling.
        ok=(p["who"][:,None]!=p["who"][None]).any(2)
        valid=ok.any(-1)
        def unbound(z):
            return (np.abs(z[:,None]-y[None,:])*ok).sum(-1)/np.maximum(ok.sum(-1),1)
        u,v=unbound(a),unbound(b)
        stay_short=(a<y)&(b<y)
        vals=dict(physical=y,early=a,late=b,delta=b-a,lower_early=a<y,lower_late=b<y,
                  both_short=stay_short,lower_contribution=(b-a)*stay_short,overshoot=over,improvement=aligned,
                  primary_common=aligned[valid],incorrect_target=(u-v)[valid],
                  extra_for_true=(aligned-(u-v))[valid],early_binding=(u-ea)[valid],late_binding=(v-eb)[valid],
                  fraction_better=eb<ea)
        totals.append({k:(z.sum(),z.size) for k,z in vals.items()})
    return S.stats(totals)


if __name__=="__main__":
    eps=SEL.selected(D.load_split(cfg17()))
    report={k:examine(k,eps) for k in ("poor","off","shuffle","moments")}
    save("pair_sensitivity",report)
    for key,v in report["poor"].items():
        print(key,*(round(v[m],5) for m in ("mean","lo","hi","n","worlds")))

