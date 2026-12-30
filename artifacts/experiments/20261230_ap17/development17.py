"""Read each earlier checkpoint once, on the same declared severe-motion walks."""
from startup import *
import replay17 as R
import score17 as S
import horizon17 as H
import selection17 as SEL
STEPS=(250,750,1250,1875,2500)


def compare():
    """A compact trajectory and small per-maze differences. The terminal checkpoint stays fixed."""
    eps=SEL.selected(D.load_split(cfg17()))
    compare=[]
    rows=[{} for _ in eps]
    report={}
    for u in STEPS:
        if u<2500:
            p=HERE/f"spatial_{u}.json"
            if not p.exists():
                save(p.stem,S.panel(u,["step_poor","poor"]))
            if not (HERE/f"horizon_{u}.json").exists():
                save(f"horizon_{u}",dict(poor=H.breakdown(u,"poor",eps)))
        data=json.loads((HERE/f"spatial_{u}.json").read_text())["poor"]
        report[u]={k:d["mean"] for k,d in data.items() if (k.startswith("age.") and ".post." in k)
                       or k in ("ray.post.hit","outcome.reward_nll","pair.late","pair.revision")}
        print(u,*[round(report[u][f"age.{n}.post.m"],4) for n in SEL.TAGS],
              "256 angle",round(report[u]["age.256.post.deg"],3),
              "revision",round(report[u]["pair.revision"],3),"hit",round(report[u]["ray.post.hit"],4))
        for i,e in enumerate(eps):
            record=S.samples(e,i,"poor",R.fetch(u,"poor",e))
            for k,v in record.items():
                if ("post." in k and k.endswith((".deg",".m",".nll",".hit"))) or k in ("pair.late","pair.revision","outcome.reward_nll"):
                    rows[i][f"{u}.{k}"]=v
    for old in STEPS[:-1]:
        for key in rows[0].keys():
            if key.startswith("2500."):
                compare.append((f"delta.{old}."+key.split(".",1)[1],key,key.replace("2500.",f"{old}.",1),"minus"))
    paired=S.stats(rows,compare)
    report["final_minus_earlier"]={k:v for k,v in paired.items() if k.startswith("delta.")}
    save("development",report)


if __name__=="__main__":
    if sys.argv[1]=="grade":
        compare()
    else:
        assert GPU and sys.argv[1]=="read"
        with runtime():
            for step in STEPS[:-1]:
                R.run(step,["poor"])
