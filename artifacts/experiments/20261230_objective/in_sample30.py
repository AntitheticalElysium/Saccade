"""A progress reading on the in-flight TRAIN histories. No parameter selection."""
from objective_base import *
from paired30 import load
from metrics17 import errors,relative


@torch.no_grad()
def check(name):
    root=OR/name/"pilot"
    ck=torch.load(root/"latest.pt",weights_only=False,mmap=True,map_location="cpu")
    net=W.model(ck["cfg"])
    net.load_state_dict(ck["model"])
    assert not ck["test"]
    k=ck["k"]
    old=RUN/"pilot"/"train.jsonl"
    for file in (old,root/"train.jsonl"):
        rows=list(map(json.loads,file.read_text().splitlines()))[max(0,k-100):k]
        assert rows[-1]["step"]==k
        print(file.parent.parent.name,"recent",np.mean([r["g1"] for r in rows]),np.mean([r["reward_forecast_1"] for r in rows]))
    if k==250:
        m,eye,digest_=load(name,k)
        for pa,pb in zip(net.parameters(),m.parameters(),strict=True): assert torch.equal(pa,pb)
        print("numbered and recovery weights match",digest_)
    archive=ck["live"].book
    real=ck["labels"].numpy()
    states=archive.belief(net.denoiser.place.fields).float()
    ok=archive.world==archive.world.max(1,True).values
    assert (ok.sum(1)==(64*k)%CAP).all()
    print("update",k,"available",int(ok[0].sum()))
    for lag in (1,4,16,32,64,128,256,512):
        keep=ok[:,lag:]&ok[:,:-lag]
        if not keep.any():continue
        new,old=states[:,lag:][keep],states[:,:-lag][keep]
        out=net.space(new,old[:,None],torch.full((len(old),1),lag))[:,0].numpy()
        target=relative(real[:,:-lag][keep],real[:,lag:][keep])
        score=errors(out,target)
        print(lag,*[float(round(score[k].mean(),4)) for k in ("m","deg","cover90","rms","nll")])


if __name__=="__main__":
    assert not GPU
    check(sys.argv[1])
