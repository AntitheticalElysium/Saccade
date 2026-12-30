"""Do not change the AP1.7 package. Exercise its exact training code in one controlled process."""
from objective_base import *
import lesson30 as L
import shutil
LIMIT=2500
GAIN=json.loads((O/"calibration.json").read_text())["gain"]
NAMES=("objective_base.py","lesson30.py","trial30.py","run.sh","calibration.json")


def contract(mode):
    assert mode=="split"
    cfg=cfg17()
    prov=signature(cfg)
    for n in NAMES:
        prov["source_sha256"][str((O/n).relative_to(ROOT))]=digest(O/n)
    prov["objective"]=dict(name=mode,mean_scale=GAIN,base=BASE["checkpoints"]["step2500.pt"])
    return cfg,prov


@contextmanager
def installed(mode):
    one=A.Pilot.one
    def measured(self):
        with L.apply(mode,GAIN) as numbers:
            row=one(self)
        v=torch.stack(numbers).view(-1,2,4).mean(0)
        row["objective_readout"]=v.tolist()
        return row
    with (patch.object(A.Pilot,"one",measured),patch.object(A,"RUN",OR/mode)):
        yield


def main():
    assert GPU and os.environ["MAMBA_DETERMINISTIC"]=="1"
    assert len(sys.argv)==3 and sys.argv[1]=="split" and sys.argv[2] in ("dry","resume","pilot","prefix")
    mode,part=sys.argv[1:]
    torch.use_deterministic_algorithms(True)
    cfg,prov=contract(mode)
    stamp=A.fingerprint(prov)
    print("objective",mode,"identity",stamp,"scale",GAIN,flush=True)
    assert A.LIMIT==LIMIT and cfg["implementation"]["pilot_updates"]==LIMIT
    with runtime():
        split=D.load_split(cfg)
        if part=="prefix":
            # A separate process. No checkpoint from this proof becomes an initial condition.
            old=OR/"original_prefix.json"
            p=A.Pilot(cfg,split,prov,False)
            expected=list(map(json.loads,(J/"run/pilot/train.jsonl").read_text().splitlines()[:4]))
            tests=[]
            for i in range(4):
                row=p.one()
                except_cost={"seconds","gpu_gib","rss_gib"}
                mismatch={k:[v,expected[i][k]] for k,v in row.items() if k not in except_cost and v!=expected[i][k]}
                print("prefix",i+1,mismatch,flush=True)
                assert not mismatch
                tests.append(row)
            report("original_prefix",dict(fingerprint=stamp,exposure=4*1024,rows=tests))
            return
        if part=="pilot":
            ready=json.loads((O/"permission.json").read_text())
            assert ready["objective"]==mode and ready["updates"]==2500 and ready["signature"]==stamp
            assert ready["full_run"] is False and shutil.disk_usage(OR).free>6*2**30
        with installed(mode):
            A.run(part,split,cfg,prov)


if __name__=="__main__":
    main()
