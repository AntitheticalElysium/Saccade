"""Secondary descriptive checks on the same frozen outputs, including the metric that was optimized."""
from objective_base import *
from comparison30 import read
from scipy.special import i0e
import score17 as SC
import csv


def decomposition(x,goal):
    fwd=MET.errors(x,goal)
    by=x[...,2]*goal[...,2]+x[...,3]*goal[...,3]
    k=fwd["kappa"]
    rot=math.log(2*math.pi)+np.log(i0e(k)) + k*(1.-by)
    pos=3*fwd["nll"]-rot
    dist=MET.norm(goal[...,:2])
    base=np.rad2deg(np.arctan2(goal[...,3],goal[...,2]))
    tv=np.maximum(0.,1.-by)
    def safe(a):return a.clip(1e-9)
    bearing=(goal[...,:2]*x[...,:2]).sum(-1)/safe(dist*MET.norm(x[...,:2]))
    return dict(m=fwd["m"],mse=fwd["m"]**2,spread=fwd["rms"],deg=fwd["deg"],
                ang_nll=rot,pos_nll=pos,sq_stationary=dist**2,
                cosine=by,turn_loss=tv,translation_length=MET.norm(x[...,:2]),
                shutter=dist,still_turn=np.abs(base),direction=np.where(dist>.05,bearing,np.nan))


def tally(name,base,update,ages="extra"):
    eps=SEL.selected(D.load_split(cfg17()))
    rows=[]
    for i,e in enumerate(eps):
        row={}
        gt,_=SC.calibration(e)
        for word,mode in (("trial",name),("control",base)):
            v=read(mode,update,"poor",e)
            date=v["stamp"]
            lags=v["lags"]
            if ages=="extra":
                z=v["extra"].astype(float)
            else:
                date=SEL.DATES
                lags=np.array(SEL.TAGS[:-1])
                z=v["ages"][:,:-1,1].astype(float)
            s=(date[:,None]-lags).clip(min=0)
            true=MET.relative(gt[s],gt[date,None])
            fields=decomposition(z,true)
            if ages=="extra":
                swap=v["reference_swap"]
                fields["swap"]=MET.norm(swap[...,:2]-true[...,:2])-fields["m"]
                for k in ("m","deg","nll"):
                    val=MET.errors(z,true)[k]
                    other=MET.errors(read(mode,update,"off",e)["extra"],true)[k]
                    fields["self_read."+k]=other-val
            for j,lag in enumerate(lags):
                ok=date>=lag
                for k,u in fields.items():
                    sample=u[:,j][ok&np.isfinite(u[:,j])]
                    row[f"{word}.{lag}.{k}"]=(sample.sum(),len(sample))
        rows.append(row)
    tags=[k[6:] for k in rows[0] if k.startswith("trial.")]
    return SC.stats(rows,[("delta."+k,"trial."+k,"control."+k,"minus") for k in tags])


def main(name,base):
    tab={p:tally(name,base,2500,p) for p in ("extra","primary")}
    for lag in (1,4,8,16,24,32,48,64,128,256,512):
        q=tab["extra"]
        print(lag,*[round(q[f"delta.{lag}.{k}"]["mean"],4)
              for k in ("m","mse","deg","pos_nll","ang_nll","self_read.m","swap")])
    report("profile_"+base,tab,O/name)


if __name__=="__main__":
    main(sys.argv[1],sys.argv[2] if len(sys.argv)>2 else "original")
