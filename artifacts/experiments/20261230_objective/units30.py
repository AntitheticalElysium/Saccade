"""Absolute distance gradients and fractional error gradients answer different questions.
Post hoc unit audit following the companion movement experiment."""
from objective_base import *
import score17 as SC
import paired30


def units(name):
    eps=SEL.selected(D.load_split(cfg17()))
    by=[]
    with paired30.target(name):
        for e in eps:
            x=R.fetch(2500,"poor",e)["ages"][:,:,1].astype(float)
            fixed,y,_=SC.baseline(e,"poor")
            err=x[...,:2]-y[...,:2]
            u0,v0=np.moveaxis(err/np.exp(x[...,4:6]),-1,0)
            rho=x[...,6]
            v=(v0-rho*u0)/(1-rho**2)
            u=u0-rho*v
            q=u*u0+v*v0
            grad=(7./3./(5.+q))[...,None]*np.stack([u,v],-1)/np.exp(x[...,4:6])
            relative=(grad*err).sum(-1)
            assert np.allclose(relative,7*q/(3*(5+q)))
            fraction=.01
            actual_gain=(3.5/3)*(np.log1p(q/5)-np.log1p(q*((1-fraction)**2)/5))
            vals={"metres":MET.norm(err),"absolute":MET.norm(grad),"fractional":relative,
                  "one_percent":actual_gain,"product":MET.norm(grad)*MET.norm(err)}
            one={}
            for j,n in enumerate(SEL.TAGS[:-1]):
                for key,v in vals.items():
                    a=v[SEL.DATES>=n,j]
                    one[str(n)+"."+key]=(a.sum(),len(a))
            by.append(one)
    tab=SC.stats(by,[(t+"_ratio","1."+t,"256."+t,"over") for t in vals])
    for j in (1,256):
        print(name,j,[tab[str(j)+"."+k]["mean"] for k in vals])
    where=O if name=="original" else O/name
    report("unit_comparison",tab,where)


if __name__=="__main__":
    units(sys.argv[1])
