"""Frozen comparisons in physical units and common colour space. Every difference is paired by maze."""
from objective_base import *
import paired30 as PX
import score17 as SC
import pic_scores17 as VP
import pictures17 as Q
import csv
from collections import defaultdict


def read(mode,update,which,e):
    if mode=="original": return R.fetch(update,which,e)
    with PX.target(mode):
        return R.fetch(update,which,e)


def path(mode):
    return J if mode=="original" else O/mode


def means(case,key):
    return {k:v["mean"] for k,v in case.items() if key(k)}


def compare(a,b,condition="poor",update=2500):
    episodes=SEL.selected(D.load_split(cfg17()))
    targets=("post.m","post.deg","post.nll","prior.m","prior.deg","post.cover90","post.yaw90","post.rms")
    tags=[f"age.{lag}.{k}" for lag in SEL.TAGS for k in targets]
    tags+=["ray.post.hit","ray.post.m","ray.post.deg","pair.late","pair.revision","pair.gone","outcome.true_contact","outcome.false_contact","outcome.reward_nll"]
    pairs=[("difference."+name,"trial."+name,"control."+name,"minus") for name in tags]
    rows=[]
    for i,e in enumerate(episodes):
        one={}
        for group,mode in (("trial",a),("control",b)):
            z=read(mode,update,condition,e)
            if mode!="original":
                assert str(z["checkpoint"])==digest_once(OR/mode/"pilot"/f"step{update:04d}.pt")
            else:
                assert str(z["checkpoint"])==BASE["checkpoints"][f"step{update:04d}.pt"]
            data=SC.samples(e,i,condition,z)
            for k in tags:
                one[group+"."+k]=data[k]
        rows.append(one)
    return SC.stats(rows,pairs),rows


from functools import lru_cache
@lru_cache
def digest_once(p):
    return digest(p)


def visual(a,b):
    tables={}
    for side,name in (("trial",a),("control",b)):
        with PX.target(name):
            tables[side]=VP.load_arrays("poor")
    x,y=tables.values()
    for k in ("id","time","kind","draws","seen","offered"):
        assert np.array_equal(x[k],y[k]),k
    mazes=[{} for i in range(96)]
    contrasts=[]
    groups=dict(hidden=np.isin(x["kind"],(1,4)),visible=x["kind"]==0,ordinary=x["kind"]==-2,
                covered=np.isin(x["kind"],(1,4))&(x["offered"]>0),unseen=x["kind"]==5)
    for cut,mask in groups.items():
        for kind in (["reference"]+[key+"."+metric for key in ("own","none") for metric in Q.MEASURE]):
            label=cut+"."+kind
            idx=x["id"][mask]
            counts=np.bincount(idx,minlength=len(mazes))
            for name,d in tables.items():
                sums=np.bincount(idx,d[kind][mask],len(mazes))
                for i,m in enumerate(mazes):
                    m[name+"."+label]=(sums[i],counts[i])
            contrasts.append(("ratio."+label,"trial."+label,"control."+label,"over"))
        for tag in tables:
            contrasts.append((tag+"."+cut+".denied_ratio",tag+"."+cut+".none.error",tag+"."+cut+".own.error","over"))
    return SC.stats(mazes,contrasts),mazes


def write(name,base="original",narrow=False):
    out=O/name
    grades={}
    central=None
    for condition in ("poor","good","clean") if not narrow else ["poor"]:
        grades[condition],rows=compare(name,base,condition)
        if condition=="poor":central=rows
        print(condition,*[round(grades[condition]["difference.age."+str(l)+".post.m"]["mean"],4) for l in (1,4,16,64,256)])
    if not narrow:
        grades["visual"],camera=visual(name,base)
        for k in ("ratio.hidden.own.error","ratio.ordinary.own.error","trial.hidden.denied_ratio"):
            print(k,grades["visual"][k])
        for row,item in zip(central,camera,strict=True):row.update(item)
        print("256 difference",grades["poor"]["difference.age.256.post.m"])
    label="against_"+base+("_initial" if narrow else "")
    report(label,grades,out)
    if not narrow:
        outrows=[]
        for i,e in enumerate(SEL.selected(D.load_split(cfg17()))):
            r={"index":i,"episode":e.key,"side":int(D.episode_fields(e)["size"])}
            for k,(v,n) in central[i].items():
                r[k+"_sum"]=float(v)
                r[k+"_n"]=int(n)
            outrows.append(r)
        with (out/(label+".csv")).open("w") as f:
            wr=csv.DictWriter(f,fieldnames=outrows[0].keys(),lineterminator="\n")
            wr.writeheader()
            wr.writerows(outrows)


if __name__=="__main__":
    write(sys.argv[1],sys.argv[2] if len(sys.argv)>2 else "original","quick" in sys.argv)

