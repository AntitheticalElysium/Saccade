"""Verify replay parity and aggregate timing replicates."""
import json
from pathlib import Path
from statistics import mean, median

OUT=Path(__file__).resolve().parent/"run"


def read(path):
    return json.loads((OUT/path).read_text())


def time_and_parity():
    profile=read("final_eager.json")+read("graph_profile.json")
    result={}
    for mode in ("native","safe","layout","graph"):
        records=[x for x in profile if x["variant"]==mode]
        warm=[x for x in records if x["kind"]=="warm"]
        hard=[x for x in records if x["kind"]=="reset_heavy"]
        assert len(warm)==3 and len(hard)==1
        checks=[x["parity"] for x in records]
        assert all(all(v==0 for k,v in x.items() if k!="total") for x in checks)
        timing={"warm_s":mean(median(x["wall_s"]) for x in warm),
                "resets_s":median(hard[0]["wall_s"]),
                "graph_steps":[x["graph_steps"] for x in records],
                "capture_s":max(x["capture_s"] for x in records),
                "tested_choices":sum(x["total"] for x in checks)}
        timing["stage_intervals_s"]={k:mean(x["profile"].get(k,0.) for x in warm)
                                      for k in warm[0]["profile"]}
        result[mode]=timing
    result["live_weights"]=read("graph_live_weights.json")
    assert result["live_weights"]["native_policy_changed"]>0
    assert all(v==0 for k,v in result["live_weights"]["parity"].items() if k!="total")
    return result


def updates():
    rows={}
    for mode in ("native","layout","graph"):
        x=(OUT/f"update_{mode}/learned/train.jsonl").read_text().splitlines()
        rows[mode]=[json.loads(line) for line in x]
        assert [r["update"] for r in rows[mode]]==list(range(1,6))
    native=rows["native"]
    reference=OUT.parents[1]/"20261204_eye_adaptation/run/learned/train.jsonl"
    previous=[json.loads(s) for s in reference.read_text().splitlines()[:5]]
    result={}
    for mode,log in rows.items():
        assert [r["tape"] for r in log]==[r["tape"] for r in native]
        assert log[0]["windows"]==native[0]["windows"]
        diff=lambda a,b:sum(abs(x-y) for x,y in zip(a["windows"],b["windows"]))
        result[mode]=dict(warmed_seconds=mean(r["sec"] for r in log[1:]),
                          selector_seconds=mean(r["select_s"] for r in log[1:]),
                          max_gib=max(r["peak_gib"] for r in log),
                          histogram_l1_vs_native=[diff(a,b) for a,b in zip(log,native)],
                          histogram_l1_vs_previous=[diff(a,b) for a,b in zip(log,previous)],
                          max_g1_delta=max(abs(a["g1"]-b["g1"]) for a,b in zip(log,native)))
    return result


if __name__=="__main__":
    out={"replay":time_and_parity(),"updates":updates()}
    (OUT/"runtime_summary.json").write_text(json.dumps(out,indent=2)+"\n")
    print(json.dumps(out,indent=2))
