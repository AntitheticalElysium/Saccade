"""Assemble the paired held-out and actual optimizer results."""
import json
from pathlib import Path
import statistics

OUT=Path(__file__).resolve().parent/"run"


def read(path):
    return json.loads(path.read_text()) if path.exists() else None


def stat(z,k,group="all"):
    val=z[k][group]
    return None if val is None else val["mean_interval"]


def main():
    out={}
    for age in ("early","mature"):
        z=read(OUT/f"{age}.json")
        if z is None:
            continue
        run={}
        for group in ("natural","event"):
            p=z[group]["forecasts"]
            st="all" if group=="natural" else "anchor"
            run[group]={name:{
                "fine_vs_uniform":stat(p[name]["uniform"],"visual"),
                "fine_vs_abrupt":stat(p[name]["abrupt"],"visual"),
                "reward_vs_uniform":stat(p[name]["uniform"],"reward",st),
                "reward_vs_abrupt":stat(p[name]["abrupt"],"reward",st),
                "hostile_vs_abrupt":z[group]["following_vs_abrupt"][name]
            } for name in ("uniform_train","abrupt","ramp")}
        round_coverage=[]
        for a in z["rounds"]:
            row={}
            for k,v in a.items():
                counts=v["window_mass"]
                row[k]=dict(modal_share=max(counts)/sum(counts),labels=v["labels"],
                            distinct_windows=sum(c>0 for c in counts))
            round_coverage.append(row)
        out[age]=dict(readouts=run,coverage=round_coverage,controls=read(OUT/f"{age}_controls.json"))
    times={}
    for steps in (64,256):
        a={}
        for mode in ("uniform","learned"):
            path=OUT/f"smoke_{mode}_{steps}.jsonl"
            if not path.exists():
                continue
            rows=[json.loads(line) for line in path.read_text().splitlines()]
            keep=[z for z in rows if z["update"]>=5]
            if not keep:
                continue
            a[mode]=dict(tape=[z["tape"] for z in rows],warm_n=len(keep),
                         seconds=statistics.mean(z["seconds"] for z in keep),
                         select=statistics.mean(z["pick_s"] for z in keep),
                         labels=statistics.mean(z["credit_s"] for z in keep),
                         total_labels=sum(z["sites"] for z in rows),
                         peak_gib=max(z["peak"] for z in rows))
        if len(a)==2:
            assert a["uniform"]["tape"]==a["learned"]["tape"][:len(a["uniform"]["tape"])]
            a["overhead"]=a["learned"]["seconds"]/a["uniform"]["seconds"]-1
        if a:
            times[steps]=a
    out["timing"]=times
    out["place_isolation"]=read(OUT/"place_isolation.json")
    (OUT/"summary.json").write_text(json.dumps(out,indent=2)+"\n")
    for age in ("early","mature"):
        if age in out:
            print(age,[(tag,out[age]["readouts"][tag]["ramp"]["fine_vs_abrupt"],
                        out[age]["readouts"][tag]["ramp"]["reward_vs_abrupt"]) for tag in ("natural","event")])
    print(times)


if __name__=="__main__":
    main()
