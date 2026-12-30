"""Is an apparent third-credit gain just sharper sampling? Diagnostic on saved predictions only."""
from objective_base import *
from eye_capture30 import OUT,SITES
from eye_fit30 import concatenate,SEEDS,KINDS,OBS
from eye_grade30 import evaluate
from scipy.special import softmax


def entropy(p):
    return -(p*np.log(np.maximum(p,1.e-300))).sum(-1)


def same_sharpness(logits,reference):
    target=entropy(reference)
    low=target*0
    high=np.ones_like(target)*512.
    score=logits-logits.max(-1,keepdims=True)
    # Solve one scalar using logits alone. Labels never enter the temperature match.
    for _ in range(33):
        test=(low+high)/2
        h=entropy(softmax(score*test[...,None],-1))
        increase=h>target
        low=np.where(increase,test,low)
        high=np.where(increase,high,test)
    p=softmax(score*((low+high)/2)[...,None],-1)
    return p,np.abs(entropy(p)-target)


def measured(arm):
    case,ids=concatenate("dev",arm,OBS)
    path=OUT/arm/"fits"
    temp=cfg17()["fixation"]["predictive_eye"]["temperature"]
    logits={k:np.stack([np.load(path/f"{k}_{seed}.npz")["logits"] for seed in SEEDS]).astype(float)/temp for k in KINDS}
    ref=softmax(logits["predict"].sum(-1),-1)
    results={}
    for mode in ("entropy","remove","only"):
        choices={"predict":ref}
        flags={}
        for k in ("space","distance","unpaired"):
            y=logits[k]
            if mode=="entropy":
                p,d=same_sharpness(y.sum(-1),ref)
                flags[k]=dict(mean_diff=float(d.mean()),max_diff=float(d.max()),fraction_over_1e5=float((d>1.e-5).mean()))
            elif mode=="remove":
                p=softmax(y[...,:2].sum(-1),-1)
            else:
                p=softmax(y[...,2],-1)
            choices[k]=p
        out,contrast,_=evaluate(case,choices,SEEDS)
        keep=("likelihood","repeat","m","degree","64.metres","256.metres","joint","detail","outcome","fixed_uncertainty","tv")
        results[mode]=dict(entropy=flags,stats={k:v for k,v in out.items() if k.partition(".")[2] in keep})
        print(mode,flags,out["space_vs_predict.likelihood"],out["distance_vs_predict.m"])
    report("eye_diagnostics_"+arm,results)


if __name__=="__main__":measured(sys.argv[1])
