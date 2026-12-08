from .confirm import *
from .online import MODE
from .bench import distance

@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    reader=T.PLAY.load_reader(T.READER)
    nets=models()
    report=[]
    for k in range(10):
        data=torch.load(OUT/f"dream{k}.pt",weights_only=False,map_location="cpu")
        data["pair"]=torch.load(OUT/f"long{k}.pt",weights_only=True)["pair"]
        score(data,reader,*nets)
        for mode in ("old",MODE):
            out=variant(mode,data,reader)
            pos=np.array([xy(r) for r in out])
            p=np.array([r["phase"] for r in out])
            scared=np.array([bool(r["frightened"]) for r in out])
            np.savez(OUT/f"tracks_{mode}_{k}.npz",xy=pos,phase=p,fright=scared)
            for actor in range(5):
                ids=np.flatnonzero(np.isfinite(pos[:,actor,0]) & (p==0))
                for t,u in zip(ids[:-1],ids[1:]):
                    if not 1<u-t<=7: continue
                    d=distance(pos[u,actor],pos[t,actor])
                    if d<=16: continue
                    opts=data["evidence"][u][actor]
                    near=any(o.select(pos[t,actor],14,.003)[0] is not None for o in opts)
                    same=sum(o.select(pos[u,actor],10,.15)[0] is not None for o in opts)
                    report.append(dict(mode=mode,k=k,actor=actor,t=int(t),u=int(u),delta=float(d),near=near,
                                       supported=same,fright=bool(scared[t:u+1].any()),phase=bool((p[t:u+1]!=0).any())))
    (OUT/"gaps.json").write_text(json.dumps(report,indent=2))
    for m in ("old",MODE):
        for player in (True,False):
            g=[r for r in report if r["mode"]==m and (r["actor"]==0)==player]
            print(m,player,len(g),np.median([v["delta"] for v in g]),Counter((v["phase"],v["fright"]) for v in g),
                  sum(v["near"] for v in g),Counter(v["supported"] for v in g),Counter(v["u"]-v["t"] for v in g))

if __name__=="__main__":
    main()
