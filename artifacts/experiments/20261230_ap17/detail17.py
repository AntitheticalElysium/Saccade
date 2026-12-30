"""Secondary readings of the locked pilot. Use the saved answers only. No fitting."""
from startup import *
import selection17 as SEL, replay17 as R, score17 as S, metrics17 as J

def analyze(update,case,eps):
    rows=[]
    for i,e in enumerate(eps):
        data=R.fetch(update,case,e)
        y=data["ages"][:,:,1].astype(float)
        (gt,d,inst,step),goal,x=S.baseline(e,case if case in S.MODE else "poor")
        dates=SEL.DATES
        r={}
        def add(k,x):
            a=np.asarray(x,dtype=float)
            assert np.isfinite(a).all()
            r[k]=a.sum(),a.size
        # Does the answer point the right way, or just say how far apart these times usually are?
        for j,n in enumerate(SEL.TAGS):
            mask=dates>=n if n!="first" else np.ones(len(dates),bool)
            real,est,traj=goal[mask,j],y[mask,j],x[mask,j]
            eij=J.errors(est,real)
            norm=J.norm
            dist=norm(real[:,:2])
            dot=(real[:,:2]*est[:,:2]).sum(1)
            gain=(norm(traj[:,:2]-real[:,:2])-eij["m"])
            k=f"age{n}."
            add(k+"vs_step",gain)
            add(k+"length",dist)
            add(k+"estimated_length",norm(est[:,:2]))
            add(k+"staying_at_reference",dist-eij["m"])
            add(k+"sq_error",eij["m"]**2)
            add(k+"sq_stationary",dist**2)
            moved=dist>.05
            add(k+"bearing_cosine",dot[moved]/(dist[moved]*norm(est[moved,:2])).clip(1.e-6))
            add(k+"heading_cosine",(real[:,2:4]*est[:,2:4]).sum(1))
            add(k+"stationary_angle",J.errors(np.tile([0.,0.,1.,0.],(len(est),1)),real)["deg"])
            add(k+"very_bad_heading",eij["deg"]>90)
            add(k+"wins",gain>0)
            if n==256:
                for label,condition in (("top",eij["rms"]>=np.quantile(eij["rms"],.75)),("bottom",eij["rms"]<=np.quantile(eij["rms"],.25))):
                    add(k+"uncertainty_"+label+"_rms",eij["rms"][condition])
                    add(k+"uncertainty_"+label+"_actual",eij["m"][condition])
        # Same current and reference evidence, two ways to express a temporal triangle.
        # This does not roll out a new estimator. It checks an identity among the model's readouts.
        use=dates>=512
        j=np.where(use)[0]
        a=y[use,SEL.TAGS.index(512)]
        b=y[use,SEL.TAGS.index(256)]
        c=y[j-32,SEL.TAGS.index(256)]
        # Compare the inferred distance between dates t-512 and t-256 from the fixed head at t-256 vs t.
        direct=J.norm(c[:,:2])
        early=dates[j]-512
        middle=dates[j]-256
        late=dates[j]
        true=J.norm(gt[middle,:2]-gt[early,:2])
        current=J.norm(J.observer(np.zeros((len(j),2)),b)-J.observer(np.zeros((len(j),2)),a))
        add("triangle.change",np.abs(direct-current))
        add("triangle.early",np.abs(direct-true))
        add("triangle.late",np.abs(current-true))
        add("triangle.improvement",np.abs(direct-true)-np.abs(current-true))
        if "return_attention" in data:
            att=data["return_attention"]
            for rnd in range(3):
                for h in range(4):
                    value=att[rnd,:,:,h]
                    k=f"round{rnd+1}.head{h+1}."
                    add(k+"previous",value[:,0])
                    add(k+"present",value[:,1])
                    add(k+"gain",value[:,1]-value[:,0])
            add("return.before",att[:,:,0].mean((0,2)))
            add("return.now",att[:,:,1].mean((0,2)))
            add("return.uplift",(att[:,:,1]-att[:,:,0]).mean((0,2)))
        rows.append(r)
    return S.stats(rows)


if __name__=="__main__":
    update=int(sys.argv[1])
    eps=SEL.selected(D.load_split(cfg17()))
    cases=sys.argv[2].split(",") if len(sys.argv)>2 else ("poor","off","moments","shuffle")
    detail={case:analyze(update,case,eps) for case in cases}
    save(f"detail_{update}",detail)
    for k,v in detail[cases[0]].items():
        if k.startswith(("age256.","triangle.","return.")):
            print(k,v)
