"""Single-look gains relative to uniform, then within-site, within-seed planned contrasts."""
from objective_base import *
import eye_fit30 as EV
import eye_capture30 as EC
from scipy.special import softmax
import score17 as S0
import csv


def teachers(d):
    z=d["z"].double().numpy()
    y=d["y"].double().numpy()
    lag=d["lag"].double().numpy()
    # Larger is better for every credit.
    labels=dict(outcome=y[...,0],detail=y[...,1],joint=(y/d["scale"].numpy()[:,None]).sum(-1))
    for j,k in enumerate(EC.FIELDS):
        for side,i in (("now",0),("next",1)):
            labels[f"{k}.{side}"]=-z[:,:,i,j]
        labels[k]=-z[:,:,:,j].mean(2)
    for i,age in enumerate(EC.RANK):
        for j,key in enumerate(("score","metres","degrees")):
            values=-lag[:,:,:,i,j]
            if age=="256":
                values[d["site"].numpy()<256]=np.nan
            labels[age+"."+key]=values.mean(-1)
            labels[age+"."+key+"_now"]=values[:,:,0]
            labels[age+"."+key+"_next"]=values[:,:,1]
    return labels


def evaluate(d,predictions,seeds):
    raw=teachers(d)
    depth=next(iter(raw.values())).shape[0]
    n=depth//EC.SITES
    assert n==EC.HOLDOUTS
    values={}
    def channel(name,x):
        assert x.shape==(depth,)
        values[name]=x.reshape(n,EC.SITES)
    for key,v in raw.items():
        center=v-v.mean(-1,keepdims=True)
        channel("oracle."+key,center.max(-1))
        channel("sd."+key,center.std(-1))
        channel("expectation."+key,v.mean(-1))
    # This uses answers after the fact. Never a deployable policy.
    for key in ("likelihood","m","degree","uncertainty"):
        index=raw[key].argmax(-1)
        for other in ("likelihood","repeat","detail","outcome","m","degree","fixed_uncertainty","64.metres","256.metres"):
            v=raw[other]
            channel("oracle_"+key+"."+other,v[np.arange(depth),index]-v.mean(-1))
    channel("reward",d["reward"].numpy())
    channel("reduced_noise",np.std(raw["likelihood"]-raw["reduced"],axis=-1))
    channel("reference_noise",np.std(raw["likelihood"]-raw["repeat"],axis=-1))
    trials={}
    for tag,p in predictions.items():
        gain={}
        for metric,v in raw.items():
            # Each seed is paired by site. Avoid an optimizer choosing from DEV.
            effect=np.einsum("snw,nw->sn",p,v-v.mean(-1,keepdims=True))
            gain[metric]=effect
            channel(tag+"."+metric,effect.mean(0))
        channel(tag+".tv",np.abs(p-1./49.).sum(-1).mean(0)/2)
        trials[tag]=gain
    contrasts={}
    for test,base in [("space","predict"),("space","unpaired"),("distance","predict"),("space","original"),
                      ("distance","original"),("original","off"),("original","shuffle")]:
        if test not in trials or base not in trials: continue
        label=test+"_vs_"+base
        contrasts[label]={}
        p,q=predictions[test],predictions[base]
        channel(label+".tv",np.abs(p-q).sum(-1).mean(0)/2)
        channel(label+".argmax",(p.argmax(-1)!=q.argmax(-1)).mean(0))
        for metric in raw:
            diff=trials[test][metric]-trials[base][metric]
            contrasts[label][metric]=np.nanmean(diff,axis=1)
            channel(label+"."+metric,diff.mean(0))
    rows=[]
    for i in range(n):
        a={}
        for k,v in values.items():
            x=v[i][np.isfinite(v[i])]
            a[k]=(x.sum(),len(x))
        rows.append(a)
    return S0.stats(rows),contrasts,values


def run(arm,fit=False):
    d,eps=EV.concatenate("dev",arm,EV.OBS)
    temp=cfg17()["fixation"]["predictive_eye"]["temperature"]
    old=d["pred"].double().numpy().sum(-1)
    pred={name:softmax(old[:,j][None]/temp,-1) for j,name in enumerate(EC.G.OPTIONS)}
    pred["original"]=pred.pop("normal")
    if fit:
        path=EC.OUT/arm/"fits"
        for name in EV.KINDS:
            z=[]
            for seed in EV.SEEDS:
                with np.load(path/f"{name}_{seed}.npz") as f:
                    assert f["kind"]==name and f["seed"]==seed and f["arm"]==arm
                    z.append(softmax(f["logits"].astype(float).sum(-1)/temp,-1))
            pred[name]=np.stack(z)
    out,contrasts,values=evaluate(d,pred,EV.SEEDS)
    if arm=="original":
        base=json.loads((J/"eye_score.json").read_text())
        for name in ("detail","outcome","combined"):
            a=out["original."+("joint" if name=="combined" else name)]["mean"]
            assert abs(a-base["normal."+name]["mean"])<1.e-8
    label="trained" if fit else "potential"
    report("eye_"+arm+"_"+label,dict(scores=out,paired_seeds=contrasts))
    flat=["likelihood","repeat","m","degree","detail","outcome","joint","fixed_uncertainty","uncertainty","256.metres","64.metres","likelihood.next","likelihood.now"]
    with (O/f"eye_{arm}_{label}.csv").open("w") as f:
        fields=["episode"]+[tag+"."+k for tag in ["expectation","oracle",*pred] for k in flat]
        writer=csv.DictWriter(f,fieldnames=fields,lineterminator="\n")
        writer.writeheader()
        for i,e in enumerate(eps):
            writer.writerow(dict(episode=e,**{k:np.nanmean(values[k][i]) for k in fields[1:]}))
    for tag in ("expectation","oracle","original","predict","space","distance","space_vs_predict","space_vs_unpaired","distance_vs_predict"):
        if tag+".likelihood" in out:
            print(tag,*[round(out[tag+"."+k]["mean"],7) for k in ("likelihood","m","degree","outcome","detail")])
    print("label variation",out["sd.likelihood"],"bf16 residual",out["reduced_noise"])
    for k in ("space_vs_predict.likelihood","space_vs_predict.m","space_vs_predict.detail","space_vs_predict.outcome","space_vs_unpaired.likelihood","distance_vs_predict.m"):
        if k in out: print(k,out[k])


if __name__=="__main__":
    run(sys.argv[1],len(sys.argv)>2 and sys.argv[2]=="trained")

