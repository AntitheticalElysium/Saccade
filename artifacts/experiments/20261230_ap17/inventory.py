from startup import *
from senses import *

if __name__=="__main__":
    cfg=cfg17()
    split=D.load_split(cfg)
    print({s:(len(items),sorted(set(x.T for x in items)),sorted(set(x.shard for x in items))[:4]) for s,items in split.items()})
    for name in ("train","dev","monitor"):
        print(name,split[name][0])
    print(D.episode_fields(split['train'][0]).keys())
    x=Walks(cfg,split)
    orig=D.Streams(x.eps,cfg["data"]["streams"],P,1,None,cfg["data"]["corpora"])
    for i in range(18):
        a,y=x.next()
        old=orig.next(64)
        assert all(np.array_equal(a[k],old[k]) for k in a if k not in ("range","felt"))
        if i in (0,15):
            print(i,a["range"].min(),a["range"].max(),a["felt"].reshape(-1,6).std(0),a["ts"][0,:10],y[0,-1],a["world"][0,-1])
    for k in ("train","dev","monitor"):
        ids={i.key for i in split[k]}
        assert len(ids)==len(split[k]) and not ids & {i.key for n in split if n!=k for i in split[n]}
    print("ok")

