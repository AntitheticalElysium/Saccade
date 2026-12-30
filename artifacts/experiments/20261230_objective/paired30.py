"""The AP1.7 judge with only the source of pilot weights and storage paths redirected."""
from objective_base import *
import score17 as S17, detail17 as details, horizon17 as H, pair_audit17 as pair, pictures17 as Q, pic_scores17 as V
import looktest17 as G

def load(name,update=2500):
    if name=="original":
        return R.load(update)
    p=OR/name/"pilot"/f"step{update:04d}.pt"
    ck=torch.load(p,weights_only=False,mmap=True,map_location="cpu")
    assert ck["k"]==update and not ck["test"] and ck["cfg"]==cfg17()
    assert ck["prov"]["objective"]["name"]==name
    for f,h in ck["prov"]["source_sha256"].items():
        assert digest(ROOT/f)==h,f
    assert digest(ROOT/"artifacts/maze_v2/manifest.json")==ck["prov"]["manifest_sha256"]["artifacts/maze_v2"]
    assert ck["prov"]["objective"]["base"]==BASE["checkpoints"]["step2500.pt"]
    assert ck["steps"]<=2280
    net=W.model(ck["cfg"])
    net.load_state_dict(ck["model"])
    eye=Eye.Candidate(ck["cfg"],net.denoiser.place.fields).to(DEV)
    eye.load_state_dict(ck["eye"])
    return net.eval().requires_grad_(False),eye.eval().requires_grad_(False),digest(p)


@contextmanager
def target(name):
    if name=="original":
        yield
        return
    out=O/name
    out.mkdir(exist_ok=True)
    with patch.object(R,"load",lambda update=2500:load(name,update)),patch.object(R,"DEST",OR/name/"replay"),patch.object(Q,"DEST",OR/name/"pictures"),patch.object(G,"DEST",OR/name/"looks"):
        yield


def trace(name):
    import calibrate30
    eps=D.load_split(cfg17())["train"][:24]
    net,_,_=load(name)
    gain=json.loads((O/"calibration.json").read_text())["gain"]
    report("pressure_"+name,calibrate30.trace(net,eps,2500,gain))


def visual(name):
    # Survey active vs denied on a single full interval, reusing the identical clock.
    with target(name),patch.object(Q,"NAMES",("own","none")):
        Q.assess("poor")


def training(name):
    ck=torch.load(OR/name/"pilot/latest.pt",map_location="cpu",mmap=True,weights_only=False)
    baseline=torch.load(RUN/"pilot/latest.pt",map_location="cpu",mmap=True,weights_only=False)
    assert ck["k"]==baseline["k"]==2500 and ck["walks"]==baseline["walks"]
    assert torch.equal(ck["labels"],baseline["labels"])
    for field in ("rng","cuda"):assert torch.equal(ck[field],baseline[field])
    for field in ("labels","version","steps"):assert ck["eye"][field]==baseline["eye"][field]
    src=list(map(json.loads,(OR/name/"pilot/train.jsonl").read_text().splitlines()))
    parent=list(map(json.loads,(RUN/"pilot/train.jsonl").read_text().splitlines()))
    assert len(src)==len(parent)==2500
    for row,ref in zip(src,parent):
        for k in ("step","frames","lr","first","max","transitions","steps"): assert row[k]==ref[k],k
    assert all(src[0][k]==parent[0][k] for k in ("g1","reward","tsp","movement","distance","reward_forecast_1"))
    rows=[]
    for date in STEPS:
        q=src[date-250:date]
        r=parent[date-250:date]
        stats={}
        for key in ("g1","tsp","movement","distance","reward_forecast_1","gn"):
            stats[key]=[float(np.mean([o[key] for o in a])) for a in [q,r]]
        stats["NLL"]=np.mean([o["objective_readout"] for o in q],axis=0)
        stats["old_NLL"]=[np.mean([o[f"spatial_{k}"] for o in r]) for k in ("before","after")]
        rows.append(dict(update=date,stats=stats))
    report("training",dict(same_stream=True,same_random=True,same_eye_budget=True,same_teacher_ledger=True,objective=name,rows=rows,
                           peak_gib=max(r["gpu_gib"] for r in src),time=sum(r["seconds"] for r in src),
                           checkpoints={p.name:digest(p) for p in sorted((OR/name/"pilot").glob("step*.pt"))}),O/name)


def score(name):
    eps=SEL.selected(D.load_split(cfg17()))
    full=R.CASES
    report("spatial",S17.panel(2500,["step_"+k for k in S17.MODE]+list(full)),O/name)
    report("detail",{c:details.analyze(2500,c,eps) for c in ("poor","off","moments")},O/name)
    report("horizon",{c:H.breakdown(2500,c,eps) for c in ("poor","off","clean")},O/name)
    report("pairs",{k:pair.examine(k,eps) for k in ("poor","off")},O/name)
    training(name)


def earlier(name):
    eps=SEL.selected(D.load_split(cfg17()))
    out={}
    for step in STEPS:
        out[step]=S17.panel(step,["poor"])["poor"]
    report("early",out,O/name)


def main():
    name,what=sys.argv[1:3]
    assert name!="original"
    if what in ("replay","picture","early","trace","eye"):
        assert GPU
        with runtime(),target(name):
            if what=="replay":
                R.run(2500,R.CASES)
            elif what=="early":
                for u in STEPS[:-1]:
                    R.run(u,["poor"])
            elif what=="picture":
                visual(name)
            elif what=="trace":
                trace(name)
            elif what=="eye":
                G.main(96)
    else:
        assert not GPU
        with target(name):
            if what=="score":score(name)
            elif what=="early_score": earlier(name)
            else:raise ValueError(what)


if __name__=="__main__":main()
