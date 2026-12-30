"""Explicit, narrow source transition for the one interrupted pilot. No other compatibility exception."""
from startup import *
import os,copy
import train17 as A

DRAWING=HERE/"drawing.py"
FILE=str(DRAWING.relative_to(ROOT))
BEFORE="6400f2b31e746dbc18343f09adcef4e27dee6fe9c75e88c77542aee425aebf89"
AFTER="f8f72814636d845e3d81620ffd22c9f3e3dc0c328d7f976f877df7c30abc1fa9"


def only_patch():
    assert digest(DRAWING)==AFTER
    text=DRAWING.read_bytes()
    assert text.count(b"81/n).long().clamp_max(80)")==1
    assert hashlib.sha256(text.replace(b"81/n).long().clamp_max(80)",b"81/n).long()")).hexdigest()==BEFORE
    event=json.loads((HERE/"sampler.json").read_text())
    assert event["valid_changes"]==0 and event["invalid"][0]==[529,7,"fresh",579,81]


def parent(prov):
    only_patch()
    new=copy.deepcopy(prov)
    assert new["source_sha256"][FILE]==AFTER
    new["source_sha256"][FILE]=BEFORE
    assert A.fingerprint(new)==json.loads((HERE/"launch.json").read_text())["signature"]
    return new


def provision():
    p=RUN/"pilot/latest.pt"
    old=torch.load(p,map_location="cpu",mmap=True,weights_only=False)
    assert old["k"]==500 and not old["test"] and old["cfg"]==cfg17()
    current=copy.deepcopy(old["prov"])
    current["source_sha256"][FILE]=AFTER
    assert parent(current)==old["prov"]
    contract=dict(historical=A.fingerprint(old["prov"]),signature=A.fingerprint(current),script=digest(Path(__file__)),
                  checkpoint=digest(p),step=500,updates=A.LIMIT,repair="clamp the last patch index only")
    save("recovery",contract)
    print(contract)


def receipt():
    stopped=list(map(json.loads,(RUN/"stopped_528.jsonl").read_text().splitlines()))
    new=list(map(json.loads,(RUN/"pilot/train.jsonl").read_text().splitlines()))
    assert len(stopped)==528 and len(new)>=529
    drop=("seconds","gpu_gib","rss_gib")
    core=lambda r:{k:v for k,v in r.items() if k not in drop}
    assert all(core(new[i])==core(stopped[i]) for i in range(528))
    save("replayed",dict(recovered_from=500,recomputed=28,identical=28,rows=stopped[500:],
                         first_repaired=new[528]))
    print("all 28 recomputed updates identical, repaired step",new[528]["step"])


def run():
    assert GPU and os.environ["MAMBA_DETERMINISTIC"]=="1"
    torch.use_deterministic_algorithms(True)
    cfg=cfg17()
    new=A.identity(cfg)
    old=parent(new)
    gate=json.loads((HERE/"recovery.json").read_text())
    assert gate["updates"]==A.LIMIT==2500 and gate["script"]==digest(Path(__file__))
    assert A.fingerprint(new)==gate["signature"]
    place=RUN/"pilot/latest.pt"
    assert place.exists()
    first=digest(place)==gate["checkpoint"]
    restore=A.Pilot.restore
    def verified(p,path):
        if first:
            assert path==place
            # The original loader verifies the exact old sources, model and optimizer.
            # The proof above covers the single possible difference. Future states
            # pin the corrected source. No checkpoint or RNG is rewritten here.
            p.prov=old
            restore(p,path)
            assert p.k==gate["step"]==500
            p.prov=new
        else:
            restore(p,path)
    with runtime(),patch.object(A.Pilot,"restore",verified):
        A.run("pilot",D.load_split(cfg),cfg,new)


if __name__=="__main__":
    {"provision":provision,"receipt":receipt,"continue":run}[sys.argv[1]]()
