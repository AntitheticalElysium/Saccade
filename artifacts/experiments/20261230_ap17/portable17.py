"""Small, portable sums and denominators to check central paired results without a GPU or original images."""
import csv
from startup import *
import replay17 as R, score17 as S, selection17 as SEL, pic_scores17 as V, metrics17 as J
import looktest17 as L
from scipy.special import softmax


def check(ledger,prefix,expected):
    a=sum(row[prefix+"_sum"] for row in ledger)
    b=sum(row[prefix+"_n"] for row in ledger)
    assert abs(a/b-expected["mean"])<1.e-6,(prefix,a/b,expected)
    assert b==expected["n"]


def export():
    eps=SEL.selected(D.load_split(cfg17()))
    scored=json.loads((HERE/"spatial_2500.json").read_text())
    vis=json.loads((HERE/"visual.json").read_text())
    ranking=json.loads((HERE/"eye_score.json").read_text())
    rows=[]
    pictures={name:V.load_arrays(name) for name in ("parent","poor")}
    for i,ep in enumerate(eps):
        row=dict(panel=i,shard=int(ep.shard),slot=int(ep.slot),layout=int(D.episode_fields(ep)["size"]))
        def col(label,value):
            data=np.asarray(value,dtype=np.float64)
            assert np.isfinite(data).all()
            row[label+"_sum"]=float(data.sum())
            row[label+"_n"]=int(data.size)
        def totals(label,part):
            row[label+"_sum"]=float(part[0])
            row[label+"_n"]=int(part[1])
        for arm in ("poor","good","clean","off","moments","shuffle","deaf","active","control"):
            a=R.fetch(2500,arm,ep)
            score=S.samples(ep,i,arm,a)
            if arm=="poor":
                base=S.samples(ep,i,"poor",None)
                for age in SEL.TAGS:
                    totals(f"step_m_{age}",base[f"age.{age}.instrument.m"])
                    totals(f"head_m_{age}",score[f"age.{age}.post.m"])
                    totals(f"step_deg_{age}",base[f"age.{age}.instrument.deg"])
                    totals(f"head_deg_{age}",score[f"age.{age}.post.deg"])
                totals("step_ray",base["ray.instrument.hit"])
                totals("step_pair",base["pair.instrument"])
                totals("post_90",score["age.256.post.cover90"])
                totals("post_50",score["age.256.post.cover50"])
                totals("post_yaw90",score["age.256.post.yaw90"])
                totals("post_yaw50",score["age.256.post.yaw50"])
                p=SEL.slices(ep)
                measured=J.distance(p["local"][:,None],a["pair"][:,:,:,1])
                col("true_dist",p["points"])
                col("early_dist",measured[:,0])
                col("later_dist",measured[:,2])
                att=a["return_attention"]
                col("attend_before",att[:,:,0].mean((0,2)))
                col("attend_now",att[:,:,1].mean((0,2)))
            for short,n in (("m","age.256.post.m"),("turn","age.256.post.deg"),("ray","ray.post.hit"),
                    ("before","pair.gone"),("after","pair.late"),("rev","pair.revision"),
                    ("contact_rev","contact.revision"),("reward","outcome.reward_nll"),
                    ("right","outcome.true_contact"),("wrong","outcome.false_contact")):
                totals(arm+"_"+short,score.get(n,(0.,0)))
        with np.load(V.Q.DEST/"parent"/f"reward{i:02d}.npz") as prior:
            s=S.event_scores(prior,i,ep)
            for dest,src in (("reward","reward_nll"),("right","true_contact"),("wrong","false_contact")):
                col("parent_"+dest,s[src])
        for which,d in pictures.items():
            own=d["id"]==i
            hidden=own&np.isin(d["kind"],[1,4])
            for mask,name in ((hidden,"hidden"),(own&(d["kind"]==-2),"random"),(own&(d["kind"]==0),"visible")):
                for treatment in V.Q.NAMES[:2] if which=="parent" else V.Q.NAMES:
                    col("_".join([which,name,treatment]),d[treatment+".error"][mask])
            if which=="poor":
                col("in_sample",d["offered"][hidden&(d["seen"]>0)]>0)
        with np.load(L.DEST/f"g{4*(i//4):02d}.npz") as eye:
            j=i%4
            assert tuple(eye["maze"][j])==(ep.shard,ep.slot)
            y=eye["y"][j].astype(float)
            pred=eye["pred"][j].astype(float)
            probs=softmax(pred.sum(-1)/float(eye["temperature"]),-1)
            centered=y-y.mean(1,keepdims=True)
            raw=np.einsum("naw,nwk->nak",probs,centered)
            both=(raw/eye["scale"][j,:,None]).sum(-1)
            for k,name in enumerate(L.OPTIONS):
                col("eye_"+name,both[:,k])
                col("eye_"+name+"_outcome",raw[:,k,0])
                col("eye_"+name+"_detail",raw[:,k,1])
        rows.append(row)
    check(rows,"poor_m",scored["poor"]["age.256.post.m"])
    check(rows,"step_m_256",scored["step_poor"]["age.256.instrument.m"])
    check(rows,"poor_hidden_own",vis["poor.hidden.own.error"])
    check(rows,"parent_hidden_own",vis["parent.hidden.own.error"])
    check(rows,"eye_normal",ranking["normal.combined"])
    with (HERE/"by_maze.csv").open("w") as handle:
        w=csv.DictWriter(handle,fieldnames=rows[0].keys(),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print("paired groups",len(rows),"columns",len(rows[0]))


if __name__=="__main__":
    export()
