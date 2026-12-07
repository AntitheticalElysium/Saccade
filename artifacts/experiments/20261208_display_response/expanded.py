"""Additional contact-centered data, held-out frame and sampled checks."""
from .interaction import *
from . import phase


def main():
    torch.set_num_threads(2)
    files=sorted(OUT.glob("train-*.pt"))
    all_rows=[torch.load(path,weights_only=True,map_location="cpu") for path in files]
    n=sum(len(r["roots"]) for r in all_rows)
    assert n==8377,n
    data={k:torch.cat([r[k] for r in all_rows]) for k in ("phase","pair","p")}
    data["phase"]=data["phase"].long()
    data["offsets"]=torch.arange(0,len(data["p"])+1,20)
    test=load("dev")
    report={}
    for name,drop in (("dense_track",False),("dense_robust",True)):
        model=train(data,6,drop)
        torch.save(dict(weights=model.state_dict(),history=6),OUT/f"{name}.pt")
        offsets=test["offsets"].numpy()
        q=predict_pair(model,test["pair"],offsets)
        values={}
        for file in sorted(OUT.glob("site*.npz")):
            site=np.load(file)
            z=torch.load(file.with_suffix(".pt"),weights_only=True)["pair"]
            pred=predict_pair(model,z,[0,len(z)])[20:]
            values.setdefault(str(site["kind"]),[]).append([float(pred[0]),float(max(pred[:3]))])
        report[name]={}
        for cut in (.5,.7,.85,.95,.99):
            report[name][str(cut)]=dict(real=metrics(q,test["phase"].numpy(),offsets,cut),
                            sites={k:(np.array(v)>=cut).sum(0).tolist() for k,v in values.items()})
        print(name,report[name],flush=True)
        (OUT/"expanded.json").write_text(json.dumps(report,indent=2))
    x,y,offsets=phase.archive("train")
    # Merge sequence boundaries explicitly to prevent a history crossing a splice.
    x=torch.cat([x[:offsets[-17]],data["p"]])
    y=torch.cat([y[:offsets[-17]],data["phase"]])
    offsets=np.r_[offsets[:-17],offsets[-17]+data["offsets"].numpy()]
    m=phase.fit("gru",x,y,offsets,False)
    torch.save(dict(weights=m.state_dict(),kind="gru",world_sha256=T.PLAY.load_reader(T.READER).world_sha256),OUT/"dense_gru.pt")
    x,y,offsets=phase.archive("dev")
    print("gru",phase.scores(y.numpy(),offsets,phase.predict(m,x,offsets).argmax(-1).numpy()),flush=True)

if __name__=="__main__":
    main()
