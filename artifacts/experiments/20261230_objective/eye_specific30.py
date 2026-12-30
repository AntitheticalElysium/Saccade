"""Post hoc analysis of frozen held-out logits. Align physical window IDs before swapping sites."""
from objective_base import *
import eye_grade30 as Gr
import eye_fit30 as E
import score17 as S
from scipy.special import softmax


def compare(arm):
    d,ids=E.concatenate("dev",arm,E.OBS)
    eps=SEL.selected(D.load_split(cfg17()))
    assert ids==[e.key for e in eps]
    sizes=np.array([D.episode_fields(e)["size"] for e in eps])
    source=np.arange(len(ids))
    for val in np.unique(sizes):
        i=np.where(sizes==val)[0]
        source[i]=np.roll(i,1)
    assert (source!=np.arange(len(ids))).all() and (sizes[source]==sizes).all()
    win=d["win"].long().numpy()
    assert np.all(np.sort(win,axis=1)==np.arange(49)[None])
    inv=win.argsort(axis=1)
    # Within-maze site index identifies the 64-step block, not an oracle.
    origin=(source[:,None]*E.SITES+np.arange(E.SITES)[None]).ravel()
    assert (d["site"].numpy()[origin]//64==d["site"].numpy()//64).all()
    f=E.OUT/arm/"fits"
    temp=cfg17()["fixation"]["predictive_eye"]["temperature"]
    def load(which):
        return np.stack([np.load(f/f"{which}_{seed}.npz")["logits"] for seed in E.SEEDS]).astype(float)/temp
    predict=load("predict")
    space=load("space")
    context=space[:,:,:,:2].sum(-1)
    third=space[:,:,:,2]
    canonical=np.take_along_axis(third,inv[None],axis=-1)
    reordered=np.take_along_axis(canonical[:,origin],win[None],axis=-1)
    assert np.array_equal(np.take_along_axis(canonical,win[None],axis=-1),third)
    logits=dict(predict=predict.sum(-1),removed=context,quarter=context+.25*third,half=context+.50*third,
                complete=context+third,foreign=context+reordered)
    true=Gr.teachers(d)
    rows=defaultdict(dict)
    result={}
    lookup={}
    for label,values in logits.items():
        p=softmax(values,-1)
        mean=np.take_along_axis(p,inv[None],-1).mean((0,1)).reshape(7,7)
        result[label]=dict(mean_choice=mean,row_distribution=mean.sum(1),col_distribution=mean.sum(0))
        lookup[label]=p
        for metric in ("likelihood","repeat","joint","outcome","detail","fixed_uncertainty","m","degree","1.metres","4.metres","64.metres","256.metres"):
            credit=true[metric]
            z=np.einsum("snw,nw->sn",p,credit-credit.mean(1,keepdims=True)).mean(0).reshape(len(eps),-1)
            for i,item in enumerate(z):
                rows[i][label+"."+metric]=(np.nansum(item),np.isfinite(item).sum())
    checks=[]
    for left,right in (("complete","foreign"),("foreign","removed"),("complete","removed"),
                       ("quarter","predict"),("half","predict"),("complete","predict"),("removed","predict")):
        for name in list(rows[0]):
            if not name.startswith(left+"."): continue
            metric=name.partition(".")[-1]
            checks.append((left+"-"+right+"."+metric,name,right+"."+metric,"minus"))
    scores=S.stats(list(rows.values()),checks)
    paired=json.loads((O/f"eye_{arm}_trained.json").read_text())["scores"]
    assert abs(scores["complete-predict.likelihood"]["mean"]-paired["space_vs_predict.likelihood"]["mean"])<1.e-9
    report("site_"+arm,dict(fixations=result,scores=scores))
    for k in ("complete-foreign","foreign-removed","complete-removed","removed-predict","quarter-predict","half-predict","complete-predict"):
        print(k,*(tuple(round(scores[k+"."+v][s],6) for s in ("mean","lo","hi")) for v in ("likelihood","m","detail","outcome")))


if __name__=="__main__":
    from collections import defaultdict
    compare(sys.argv[1])
