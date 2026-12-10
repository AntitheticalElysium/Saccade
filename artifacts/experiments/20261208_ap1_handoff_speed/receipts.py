"""Combine throughput, tail checks, and the four-store continuation receipts."""
import json
import numpy as np

from .compare import OUT,compare
from .speed import FLAGS


def save(name,result):
    (OUT/name).write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


def throughput():
    def read(steps,variant,tag):
        return json.loads((OUT/f"bench_{steps}_{variant}_{tag}"/"result.json").read_text())
    variant="+".join(FLAGS)
    native,fast=[(read(64,key,"free"),read(256,key,"free")) for key in ("base",variant)]
    early=read(64,variant,"early")
    longclock=read(64,variant,"clock")
    def steady(pair):
        return (12500*pair[0]["mean"]+3125*pair[1]["mean"])/3600
    def total(statistic):
        return (5000*statistic(early)+7500*statistic(fast[0])+3125*statistic(fast[1]))/3600
    update_hours=total(lambda r:r["mean"])
    monitors=longclock["monitor_seconds"]*10/3600
    out=dict(native_all_bootstrap=steady(native),fast_all_bootstrap=steady(fast),
             fast_workload=update_hours,monitor_seconds=longclock["monitor_seconds"],
             with_monitors=update_hours+monitors,remaining_to_18=18-monitors-update_hours,
             slowest_measured_steps_with_monitors=total(lambda r:max(r["times"]))+monitors)
    if (OUT/"resume.json").exists():
        q=json.loads((OUT/"resume.json").read_text())
        out["estimated_write_seconds"]=20*np.mean(q["checkpoint_seconds"])
    save("budget.json",out)
    return out


def tails():
    out={}
    for cohort in ("natural","ending"):
        z=dict(np.load(OUT/f"{cohort}.npz"))
        ok=(z["reward"]!=0)&~z["end"]
        out[cohort]={}
        for arm in ("fixed40","fixed80","ramp80"):
            value=z.get(arm,z.get(arm+arm[-2:]))
            diff=(value-z["uniform"])[:,:32]
            d=diff[ok]
            out[cohort][arm]=dict(sites=len(d),loss_gt_one=int((d< -1).sum()),
                                  gain_gt_one=int((d>1).sum()),
                                  quantiles=np.quantile(d,[.01,.5,.99]).tolist(),
                                  late_half=float(diff[:,16:][ok[:,16:]].mean()))
    save("tails.json",out)


def pilot():
    rows={}
    for name in ("native40","uniform_world","fixed40_world","fixed80_world","ramp_world","ramp_to40",
                 "native_repeat","fast_repeat"):
        path=OUT/name/"quality.json"
        if not path.exists():
            continue
        q=json.loads(path.read_text())
        rows[name]={key:float(np.mean([sample[key] for sample in q["heldout"]])) for key in q["heldout"][0]}
    for arm,val in rows.items():
        if "uniform_world" in rows:
            val["g1_vs_uniform_percent"]=100*(val["g1"]/rows["uniform_world"]["g1"]-1)
    if "fixed40_world" in rows:
        rows["native_vs_fused"]=compare(OUT/"native40",OUT/"fixed40_world")
    if "fast_repeat" in rows:
        rows["native_vs_native"]=compare(OUT/"native40",OUT/"native_repeat")
        rows["fused_vs_fused"]=compare(OUT/"fixed40_world",OUT/"fast_repeat")
        rows["repeat_native_vs_fused"]=compare(OUT/"native_repeat",OUT/"fast_repeat")
    save("coadaptation.json",rows)
    return rows


if __name__=="__main__":
    print(throughput())
    tails()
    print(pilot())
