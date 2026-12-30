"""Follow-up on sampling coverage, same frozen pilot, no training.
Before selecting any cases, draw three alternative candidate sets from the original sampler,
with no access to the scoring labels. Score only the pre-existing long-return panel.
For each target compare draws that happened to offer a qualifying sighting and those that did not.
"""
from startup import *
import pictures17 as Q, score17 as CS, selection17 as SEL, replay17 as R, world17 as W
import drawing as G
import offer_trace17 as OT
import time
from dataclasses import replace
from functools import lru_cache

OUT=RUN/"offers"
SEEDS=(170003,270007,370009)
source=Q.frames


@lru_cache(maxsize=1)
def hidden():
    out={}
    for j,(times,kind) in source().items():
        ok=np.isin(kind,[1,4]).any(1)
        out[j]=times[ok],kind[ok]
    return out


def another(net,live,t,a,seed):
    # Query side only. The original notes remain attached to their own time and cell.
    g=G.Draw(net,live.book,a.now,t,a.prior,W.dice(seed))
    ix=ids(g.contents.shape[1],g.cell)%(g.cell.shape[-1])!=0
    for s in range(4):
        v=a.now.notes[...,16*s:16*s+16].gather(2,g.cell[...,None].expand(-1,-1,-1,16)).flatten(1,2)
        both=G.cat((g.notes[...,16*s:16*s+16].to(v.dtype),v),1)
        g.snapshot[s]=F.pad(g.contents[:,:,s]+both.to(g.contents.dtype)*ix[None,:,None],(0,0,0,1))
    return g


class Revisit:
    def __init__(self,net,reader,offset,eps):
        self.net=net
        self.original=Q.Grader(net,reader,offset,eps,("own","trusted"),"poor",1)
        self.data=[]
        self.trace=[]
        self.control=False
        self.offset=offset

    def __call__(self,eps,k,t,live,a,seed):
        if not k:
            return
        if not self.control:
            same=another(self.net,live,t,a,seed+302)
            assert torch.equal(same.key,a.draw.key) and torch.equal(same.meta,a.draw.meta)
            for s in range(4):
                assert torch.equal(same.snapshot[s],a.draw.snapshot[s])
            self.control=True
            del same
        for j,step in enumerate(SEEDS):
            alternate=another(self.net,live,t,a,seed+step)
            self.original.data=[]
            observers=[]
            with patch.object(Q,"Active",OT.observe(observers)):
                self.original(eps,k,t,live,replace(a,draw=alternate),seed)
            self.trace.extend(OT.evaluate(observers,self.original.data,k))
            for row in self.original.data:
                who,at=map(int,(row["id"][0,0],row["time"][0,0]))
                ix=np.flatnonzero(np.isin(row["kind"][0],[1,4]))
                self.data.extend((who,at,int(i),j+1,int(row["offered"][0,i]),float(row["own.error"][0,i]),
                                  float(row["trusted.error"][0,i])) for i in ix)
            del alternate


@torch.no_grad()
def collect():
    net,_,stamp=R.load()
    training=Q.DEST/"poor"/"reader.pt"
    head=torch.load(training,map_location=DEV,weights_only=False)
    assert head["stamp"]==stamp
    reader=Q.J.Reader.__new__(Q.J.Reader)
    reader.net,reader.error=head["net"],head["error"]
    eps=SEL.selected(D.load_split(net.cfg))
    timer=time.monotonic()
    with patch.object(Q,"frames",hidden):
        for i in range(0,len(eps),4):
            path=OUT/f"{i:02d}.npz"
            if path.exists():
                assert np.load(path)["checkpoint"]==stamp
                continue
            group=eps[i:i+4]
            item=Revisit(net,reader,i,group)
            R.play(net,group,"poor",item,skip_answers=True)
            assert item.control
            R.pack(path,data=np.array(item.data),trace=np.array(item.trace),checkpoint=stamp)
            print(i+len(group),len(item.data),round(time.monotonic()-timer,1),round(torch.cuda.max_memory_allocated()/2**30,2),flush=True)


def grade():
    pool={}
    traces=[]
    for i in range(0,96,4):
        with np.load(Q.DEST/"poor"/f"group{i:02d}.npz") as z:
            keep=np.flatnonzero(np.isin(z["kind"],[1,4]))
            a,b,c,x,y,seen=[z[k][keep] for k in ("id","time","offered","own.error","trusted.error","seen")]
            for n,k in enumerate(keep):
                pool[int(a[n]),int(b[n]),k%81]=[[c[n],x[n],y[n]],[],[],[],seen[n]]
            stamp=z["checkpoint"]
        with np.load(OUT/f"{i:02d}.npz") as q:
            assert q["checkpoint"]==stamp
            traces.append(q["trace"])
            for m,t,k,j,r,u,v in q["data"]:
                row=pool[int(m),int(t),int(k)]
                assert not len(row[int(j)])
                row[int(j)]=[r,u,v]
    assert len(pool)==11349
    rows=[]
    tr=np.concatenate(traces)
    for m in range(96):
        array=np.array([v[:4] for k,v in pool.items() if k[0]==m and v[4]>0],float).reshape(-1,4,3)
        offered=array[:,:,0]>0
        flip=offered.any(1)&~offered.all(1)
        def avg(y): return np.sum(y),np.size(y)
        row={"any":avg(offered.any(1)),"one":avg(offered),"switch":avg(flip)}
        for n,s in enumerate(("own","trusted")):
            values=array[flip,:,1+n]
            def mean(mask): return (values*mask).sum(1)/mask.sum(1)
            a=mean(offered[flip])
            b=mean(~offered[flip])
            row[s+".with"]=avg(a)
            row[s+".without"]=avg(b)
            row[s+".saved"]=avg(b-a)
        for which,tag in enumerate(("own","trusted")):
            sel=tr[(tr[:,0]==m)&(tr[:,2]==which)]
            for i,key in enumerate(("concentration","mass","nonnull","all_older")):
                row[tag+"."+key]=avg(sel[:,5+i])
            for layer in range(4):
                row[tag+".concentration"+str(layer)]=avg(sel[sel[:,3]==layer,5])
        rows.append(row)
    result=CS.stats(rows)
    assert result["switch"]["n"]==9944
    save("offers",result)
    print(result)


if __name__=="__main__":
    if sys.argv[1]=="grade": grade()
    else:
        assert GPU
        with runtime(): collect()

