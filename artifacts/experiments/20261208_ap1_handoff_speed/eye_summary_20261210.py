"""Reporting for the directly acquired trajectories and one-to-eight-step outlook."""
import json
import numpy as np
from .eye_mechanism_results import OUT, estimate


def compress():
    res={}
    for group in ("natural","ending"):
        src=sorted(OUT.glob(f"random_control_{group}_*.npz"))
        z={}
        for f in src:
            with np.load(f) as q:
                for k in q:
                    z.setdefault(k,[]).append(q[k])
        if not src:
            continue
        z={k:np.stack(v) for k,v in z.items()}
        r=z["reward"][0];end=z["end"][0];n=len(r)
        rg=np.random.default_rng(78211).integers(n,size=(3500,n))
        g={}
        for p in ("replay80","replay100"):
            h={}
            for d in (1,2,4,8):
                dif=z[f"{p}_d{d}"]-z[f"uniform_d{d}"]
                relevant=(r[:,d-1:]!=0)&~end[:,d-1:]
                h[d]={"nonzero":estimate(dif,relevant,rg),"all":estimate(dif,np.ones_like(relevant),rg)}
            p_event=1-z[p+"_pzero"];u_event=1-z["uniform_pzero"]
            actual=r!=0;valid=np.ones_like(actual)
            g[p]=dict(horizons=h,event_brier=estimate((p_event-actual[None])**2-(u_event-actual[None])**2,valid,rg),
                      mean_pred=round(float(p_event.mean()),6),native_expected=round(float(u_event.mean()),6),
                      observed_nonzero=round(float(actual.mean()),6))
        f=OUT/f"late_pure_{group}.npz"
        if f.is_file():
            with np.load(f) as late, np.load(OUT/f"cross_{group}.npz") as original:
                for arm in ("uniform","final80"):
                    delta=(late["learned"]-original[arm])[None]
                    g["late_pure-"+arm]={"joint":estimate(delta[:,:,:32]+delta[:,:,32:64],valid,rg),
                                        "nonzero":estimate(delta[:,:,:32],(r!=0)&~end,rg),
                                        "visual":estimate(delta[:,:,64:],valid[:,:1],rg)}
                    if end.any():
                        g["late_pure-"+arm]["terminal"]=estimate(delta[:,:,32:64],end,rg)
        res[group]=g
    for group in ("natural","ending"):
        rows=[]
        for i in (0,1):
            path=OUT/f"eye_fine_evidence_{group}_{i}.json"
            if path.exists():
                rows.extend(json.loads(path.read_text()))
        if rows:
            vals=np.array([r["scores"] for r in rows]);delta=vals[:,1,2]-vals[:,0,0]
            gpu=np.array([r["gpu"] for r in rows])
            g=dict(corr=float(np.corrcoef(gpu,delta)[0,1]),mae=float(abs(delta-gpu).mean()),sign_agreement=float((np.sign(gpu)==np.sign(delta)).mean()))
            for sign in (-1,1):
                use=sign*gpu>0
                effect=lambda a,b:float((vals[:,:,a]-vals[:,:,b]).mean(1)[use].mean())
                g[sign]=dict(n=int(use.sum()),sharp=effect(2,0),blurred=effect(3,1))
            res.setdefault(group,{})["fine"]=g
    (OUT/"eye_confirmation.json").write_text(json.dumps(res,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    compress()
