"""Standard-library checks on the published tables. No model, workstation or training data needed."""
import csv, json, math
from pathlib import Path

ROOT=Path(__file__).resolve().parent
read=lambda name:json.loads((ROOT/f"{name}.json").read_text())


def ledger():
    with (ROOT/"by_maze.csv").open() as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==96 and len({(r["shard"],r["slot"]) for r in rows})==96
    groups={"all":rows,**{s:[r for r in rows if r["layout"]==s] for s in ("9","15")}}
    out={}
    for size,part in groups.items():
        assert len(part)==(96 if size=="all" else 48)
        group={}
        for name in rows[0]:
            if name.endswith("_sum"):
                name=name[:-4]
                n=sum(int(r[name+"_n"]) for r in part)
                if not n:
                    continue
                accum=math.fsum(float(r[name+"_sum"]) for r in part)
                group[name]=dict(n=n,mean=accum/n)
        out[size]=group
    return out


def main():
    data=ledger()
    full=data["all"]
    primary,visible,eye=read("spatial_2500"),read("visual"),read("eye_score")
    count=0
    def check(k,v):
        nonlocal count
        assert full[k]["n"]==v["n"] and abs(full[k]["mean"]-v["mean"])<1e-6,k
        count+=1
    for age in (1,4,16,64,256,512,"first"):
        for key in ("m","deg"):
            check(f"step_{key}_{age}",primary["step_poor"][f"age.{age}.instrument.{key}"])
            check(f"head_{key}_{age}",primary["poor"][f"age.{age}.post.{key}"])
    for mode in ("poor","off","good","clean","deaf","moments","shuffle","control","active"):
        for k,f in (("m","age.256.post.m"),("turn","age.256.post.deg"),("ray","ray.post.hit"),
                    ("before","pair.gone"),("after","pair.late"),("rev","pair.revision"),
                    ("contact_rev","contact.revision"),("right","outcome.true_contact"),
                    ("wrong","outcome.false_contact"),("reward","outcome.reward_nll")):
            check(f"{mode}_{k}",primary[mode][f])
    for who in ("parent","poor"):
        for group,long_name in (("hidden","hidden"),("visible","visible"),("random","ordinary")):
            for arm in ("own","none") if who=="parent" else ("own","none","no_direction","instrument","trusted"):
                check(f"{who}_{group}_{arm}",visible[f"{who}.{long_name}.{arm}.error"])
    for arm in ("normal","off","shuffle"):
        check(f"eye_{arm}",eye[arm+".combined"])
        for term in ("outcome","detail"):
            check(f"eye_{arm}_{term}",eye[f"{arm}.{term}"])
    check("in_sample",visible["identity_possible.fraction_offered"])
    with (ROOT/"trajectory.csv").open() as f:
        t=list(csv.DictReader(f))
    assert len(t)==2500 and all(float(v["step"])==i+1 and all(math.isfinite(float(z)) for z in v.values()) for i,v in enumerate(t))
    assert read("training")["same_stream_state_as_parent"]
    assert read("training")["same_training_manifest"]
    assert read("resume")["mismatches"]==0
    assert read("replayed")["identical"]==28
    assert read("sampler")["valid_changes"]==0
    assert abs(read("check_2500")["metres"]-full["poor_m"]["mean"])<1.e-7
    print(f"Verified {count} aggregate scores, 96 separate mazes and 2500 training records")
    for name,values in data.items():
        print(name,{k:round(values[k]["mean"],6) for k in ("poor_m","step_m_256","poor_turn","poor_hidden_own","parent_hidden_own","poor_hidden_none","true_dist","later_dist")})


if __name__=="__main__":
    main()
