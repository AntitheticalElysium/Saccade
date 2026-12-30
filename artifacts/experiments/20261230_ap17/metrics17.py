"""Independent scoring. These functions are not imported into training."""
import numpy as np
from scipy import stats, special


def turn(a,x):
    u,v=np.moveaxis(x,-1,0)
    return np.stack([np.cos(a)*u-np.sin(a)*v,np.sin(a)*u+np.cos(a)*v],axis=-1)


def norm(x):
    return np.linalg.norm(x,axis=-1)


def relative(old,new):
    # Current camera in earlier axes. No torch or network routine.
    q=turn(-old[...,2],new[...,:2]-old[...,:2])
    a=new[...,2]-old[...,2]
    return np.concatenate([q,np.stack([np.cos(a),np.sin(a)],axis=-1)],axis=-1)


def observer(point,rel):
    # Old point in current camera axes.
    f,l=np.moveaxis(point[...,:2]-rel[...,:2],-1,0)
    c,s=rel[...,2],rel[...,3]
    return np.stack((c*f+s*l,c*l-s*f),-1)


def distance(local,rel):
    xy=observer(local,rel)
    return norm(xy[...,0,:]-xy[...,1,:])


def errors(pred,y):
    delta=pred[...,:2]-y[...,:2]
    theta=np.arctan2(pred[...,3]*y[...,2]-pred[...,2]*y[...,3],
                     pred[...,2]*y[...,2]+pred[...,3]*y[...,3])
    values=dict(m=norm(delta),deg=np.abs(np.rad2deg(theta)))
    if pred.shape[-1]==8:
        scale=np.exp(pred[...,4:6])
        u,v=np.moveaxis(delta/scale,-1,0)
        rho=pred[...,6]
        q=u**2+(v-rho*u)**2/(1-rho**2)
        k=np.expm1(pred[...,7])
        mass=1-(1+q/5)**(-2.5)
        mass_yaw=2*stats.vonmises.cdf(np.abs(theta),k)-1
        loss=(np.log(2*np.pi)+np.log(scale).sum(-1)+.5*np.log(1-rho**2)+3.5*np.log1p(q/5)
              +np.log(2*np.pi)+np.log(special.i0e(k))+k*(1-np.cos(theta)))/3
        values.update(nll=loss,
                      rms=np.sqrt((scale**2).sum(-1)*5/3),kappa=k,
                      cover50=mass<=.5,cover90=mass<=.9,
                      yaw50=mass_yaw<=.5,yaw90=mass_yaw<=.9)
    return values


def validate():
    rng=np.random.default_rng(795)
    # Known directed displacement and a global change of origin should leave distance unchanged.
    old=rng.normal(size=(200,2,3))
    local=rng.normal(size=(200,2,2))
    targets=turn(old[...,2],local)+old[...,:2]
    answer=norm(targets[:,0]-targets[:,1])
    cur=rng.normal(size=(200,1,3))
    exact=relative(old,cur)
    other=relative(old,rng.normal(size=cur.shape))
    diff=float(np.max(np.abs(distance(local,exact)-answer)))
    rigid=float(np.max(np.abs(distance(local,other)-distance(local,exact))))
    wrong=exact.copy()
    wrong[:,1,0]+=.5
    gain=float((np.abs(distance(local,wrong)-answer)-np.abs(distance(local,exact)-answer)).mean())
    assert max(diff,rigid)<1.e-10 and gain>.1
    # Distribution calibration should not be inferred from the shape of a head.
    n=50000
    y=np.broadcast_to([0.,0.,1.,0.],(n,4))
    p=np.zeros((n,8))
    sig=1/np.sqrt(rng.chisquare(5,n)/5)
    p[:,:2]=rng.normal(size=(n,2))*sig[:,None]
    phi=rng.vonmises(0.,15,n)
    p[:,2:4]=np.stack((np.cos(phi),np.sin(phi)),-1)
    p[:,-1]=np.log(16.)
    val=errors(p,y)
    coverage={k:float(val[k].mean()) for k in ("cover50","cover90","yaw50","yaw90")}
    assert all(abs(f-int(k[-2:])/100)<.01 for k,f in coverage.items())
    return dict(known=diff,rigid=rigid,corrected_m=gain,coverage=coverage)


if __name__=="__main__":
    import json
    from pathlib import Path
    value=validate()
    print(value)
    Path(__file__).with_name("judge_positive.json").write_text(json.dumps(value,indent=2)+"\n")

