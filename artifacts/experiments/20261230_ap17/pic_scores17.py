"""Visual guardrails in common units, with uncertainty over whole mazes."""
from startup import *
import pictures17 as Q, selection17 as SEL
import score17 as S

GROUPS=("parent","poor","clean","good")


def load_arrays(which):
    items=[]
    for p in sorted((Q.DEST/which).glob("group*.npz")):
        with np.load(p) as d:
            items.append({k:v for k,v in d.items() if k!="checkpoint"})
    b={k:np.concatenate([row[k] for row in items]) for k in items[0]}
    rows=np.lexsort((np.arange(len(b["id"]))%81,b["kind"],b["time"],b["id"]))
    b={k:v[rows] for k,v in b.items()}
    assert len(rows)==96*64*81
    return b


def summary(names=GROUPS):
    data={n:load_arrays(n) for n in names}
    eps=SEL.selected(D.load_split(cfg17()))
    x=data["poor"]
    for b in data.values():
        for k in ("id","time","kind"):
            assert np.array_equal(x[k],b[k])
    normal=x["kind"]==-2
    hidden=np.isin(x["kind"],[1,4])
    assert hidden.sum()==11349 and (hidden&(x["seen"]>0)).sum()==9944
    assert np.all(x["offered"]<=x["seen"]+1)
    cuts=dict(hidden=hidden,near=x["kind"]==1,changed_angle=x["kind"]==4,visible=x["kind"]==0,novel=x["kind"]==5,
              ordinary=normal,identity_possible=hidden&(x["seen"]>0),
              offered=hidden&(x["offered"]>0),missed=hidden&(x["offered"]==0)&(x["seen"]>0))
    values=[{} for _ in eps]
    compare=[]
    def include(name,mask,x):
        ids=b["id"][mask]
        n=np.bincount(ids,minlength=96)
        v=np.bincount(ids,x[mask],minlength=96)
        for i in range(96):
            values[i][name]=(v[i],n[i])
    for who,b in data.items():
        for group,mask in cuts.items():
            tag=who+"."+group+"."
            include(tag+"reference",mask,b["reference"])
            for method in (Q.NAMES if who=="poor" else Q.NAMES[:2]):
                for what in Q.MEASURE:
                    include(tag+method+"."+what,mask,b[method+"."+what])
                if method!="own":
                    for metric in ("error","pure","pure_light"):
                        own=tag+"own."+metric
                        side=tag+method+"."+metric
                        compare.append((tag+method+"_over_own."+metric,side,own,"over"))
                        compare.append((tag+method+"_minus_own."+metric,side,own,"minus"))
            for metric in ("error","pure","pure_light"):
                compare.append((tag+"relative_to_parent."+metric,tag+"own."+metric,"parent."+group+".own."+metric,"over"))
    for k in ("hidden","identity_possible"):
        include(k+".fraction_offered",cuts[k],(x["offered"]>0).astype(float))
        include(k+".number_offered",cuts[k],x["offered"])
        include(k+".number_possible",cuts[k],x["seen"])
    if "parent" in names:
        for i,ep in enumerate(eps):
            with np.load(Q.DEST/"parent"/f"reward{i:02d}.npz") as prior:
                assert tuple(prior["group"])==(ep.shard,ep.slot)
                for k,v in S.event_scores(prior,i,ep).items():
                    values[i]["parent.outcome."+k]=(float(v.sum()),len(v))
            data_i=Q.R.fetch(2500,"poor",ep)
            for k,v in S.event_scores(data_i,i,ep).items():
                values[i]["pilot.outcome."+k]=(float(v.sum()),len(v))
                if i==0:
                    compare.append(("pilot.minus_parent."+k,"pilot.outcome."+k,"parent.outcome."+k,"minus"))
    out=S.stats(values,compare)
    save("visual",out)
    for k in ("parent.hidden.own.error","poor.hidden.own.error","poor.hidden.relative_to_parent.error","poor.hidden.none_over_own.error",
              "poor.hidden.instrument_over_own.error","poor.hidden.trusted_over_own.error","poor.hidden.no_direction_over_own.error",
              "poor.ordinary.relative_to_parent.error","identity_possible.fraction_offered","pilot.outcome.true_contact","parent.outcome.true_contact"):
        print(k,out.get(k))


if __name__=="__main__":
    summary(tuple(sys.argv[1:]) or GROUPS)
