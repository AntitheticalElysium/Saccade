"""Episode-level paired intervals, same test histories under different acquisition."""
from pathlib import Path
import json
import numpy as np

OUT=Path(__file__).parent/"run"


def ratio(delta, mask, resamples):
    counts=mask.sum(1)
    sums=(delta*mask).sum(1)
    mean=sums.sum()/counts.sum()
    estimates=sums[resamples].sum(1)/counts[resamples].sum(1)
    eligible=counts>0
    n=counts.sum()
    loo=(sums.sum()-sums[eligible])/(n-counts[eligible])
    return dict(n=int(n),episodes=int(eligible.sum()),delta=float(mean),
                ci=np.quantile(estimates,[.025,.975]).tolist(),lower=float(np.quantile(estimates,.05)),
                leave_one_out=[float(loo.min()),float(loo.max())])


def evaluate(path):
    raw=dict(np.load(path))
    for key in ("fixed40","fixed80","late40"):
        old=key+key[-2:]
        if old in raw:
            raw[key]=raw.pop(old)
            raw["names"][raw["names"]==old]=key
    episodes=raw["episodes"]
    assert len(episodes)==len(np.unique(episodes))
    boot=np.random.default_rng(5701).integers(len(episodes),size=(5000,len(episodes)))
    reward,end=raw["reward"],raw["end"]
    reports={}
    pairs=[(k,"uniform") for k in raw["names"][1:]]
    pairs += [("fixed40","ramp40"),("late40","fixed40"),("fixed80","ramp80"),
              ("fixed40","uniform40"),("fixed40","fixed80"),("ramp40","ramp80")]
    for a,b in pairs:
        diff=raw[a]-raw[b]
        assert np.isfinite(diff).all()
        metrics={"visual":(diff[:,64:],np.ones_like(diff[:,64:],bool)),
                 "reward_changed":(diff[:,:32],(reward!=0)&~end),
                 "reward_negative":(diff[:,:32],(reward<0)&~end),
                 "reward_positive":(diff[:,:32],(reward>0)&~end),
                 "reward_zero":(diff[:,:32],(reward==0)&~end),
                 "continue":(diff[:,32:64],~end),
                 "terminal":(diff[:,32:64],end)}
        reports[f"{a}-{b}"]={k:ratio(v.astype(float),m,boot) for k,(v,m) in metrics.items() if m.any()}
    return reports


if __name__=="__main__":
    summary={}
    for name in ("natural","ending"):
        f=OUT/f"{name}.npz"
        if not f.exists():
            continue
        summary[name]=evaluate(f)
        for key,x in summary[name].items():
            print(name,key, {k:[round(v["delta"],5),round(v["lower"],5)] for k,v in x.items()})
    (OUT/"paired.json").write_text(json.dumps(summary,indent=2)+"\n")
