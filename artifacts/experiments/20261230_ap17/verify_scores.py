"""Independent cross-checks on held-out outputs, with no calls to a trained network."""
from startup import *
import replay17 as R, selection17 as SEL
import score17 as S, metrics17 as J


def validate(update=2500,cases=R.CASES,amount=96):
    eps=SEL.selected(D.load_split(cfg17()))[:amount]
    checkpoint=digest(RUN/"pilot"/f"step{update:04d}.pt")
    physical=[]
    records=[]
    for i,e in enumerate(eps):
        z={n:R.fetch(update,n,e) for n in cases}
        assert all(q["checkpoint"]==checkpoint for q in z.values())
        a=z["poor"]
        assert np.isfinite(a["ages"]).all()
        # The extra readings and primary series were asked in different-shaped operations.
        dt=a["stamp"]
        mask=np.isin(dt,SEL.DATES)
        duplicate=a["extra"][mask][:,[np.flatnonzero(a["lags"]==k)[0] for k in SEL.TAGS[:-1]]]
        delta=np.abs(duplicate-a["ages"][:,:-1,1])
        # Heading cosine and sine are read before a choice of axis is made.
        norm=J.norm(a["ages"][...,2:4])
        # Independent camera displacement from the stored global difference in the maze, a complex rotation.
        mat=D.episode_fields(e)["geometry"].numpy()
        point=mat[:,336].astype(float)+1j*mat[:,337]
        ahead=mat[:,8].astype(float)+1j*mat[:,9]
        ahead/=np.abs(ahead)
        end=SEL.DATES[SEL.DATES>=256]
        start=end-256
        answer=a["ages"][-len(end):,4,1].astype(float)
        xy=answer[:,0]+1j*answer[:,1]
        angle=answer[:,2]+1j*answer[:,3]
        err=np.abs(point[start]+xy*ahead[start]-point[end])
        theta=np.abs(np.angle(angle*ahead[start]/ahead[end],deg=True))
        physical.extend(np.stack((err,theta),1))
        out=dict(heading_length_maxerror=np.max(abs(norm-1)),same_answer_delta=float(delta.max()),
                 slice_count=len(err),distinct=int(len(a["pair"])),
                 weights_rows=a["return_attention"].shape[1])
        # Comparisons change the retrieval mechanism only after there is an archive.
        for name,b in z.items():
            if name in ("off","round1","round2","round3","moments","shuffle","deaf"):
                assert np.array_equal(a["check"][:8],b["check"][:8])
                out[name+"_check"]=float(np.max(np.abs(b["check"]-a["check"])))
            if name in ("active","control"):
                event=SEL.contact(e)
                if not event:
                    assert np.array_equal(a["ages"],b["ages"])
                else:
                    cut=event[name]
                    prior=SEL.DATES<cut
                    assert np.array_equal(a["ages"][prior],b["ages"][prior])
                    assert np.array_equal(a["pair"][event["case"],:2],b["pair"][event["case"],:2])
                    out[name+"_check"]=float(np.max(np.abs(b["check"]-a["check"])))
        records.append(out)
    mean=np.mean(physical,axis=0)
    main=HERE/f"spatial_{update}.json"
    summary={k:float(np.max([r[k] for r in records if k in r])) for k in set().union(*(r.keys() for r in records))}
    summary.update(metres=mean[0],degrees=mean[1],n=len(physical),captures=len(eps),
                   exact_matches=sum(r["weights_rows"] for r in records),pairs=sum(r["distinct"] for r in records))
    print(summary,flush=True)
    if amount==96 and main.exists():
        original=json.loads(main.read_text())["poor"]
        assert abs(mean[0]-original["age.256.post.m"]["mean"])<1.e-5
        assert abs(mean[1]-original["age.256.post.deg"]["mean"])<1.e-4
        assert summary["pairs"]==1387
        save(f"check_{update}",summary)


if __name__=="__main__":
    validate(amount=int(sys.argv[1]) if len(sys.argv)>1 else 96)
