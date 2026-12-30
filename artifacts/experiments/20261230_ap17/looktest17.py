"""Counterfactual test on held out uniform-look histories. No eye release or update."""
from startup import *
import senses, replay17 as R, selection17 as SEL, world17 as W, eye17 as Eye
import time
from score17 import stats

DEST=RUN/"looks"
OPTIONS=("normal","off","shuffle")


def fixed(e,k):
    return np.random.default_rng([17101,e.shard,e.slot,k]).integers(0,min(T,CAP-k)-1)


class Probe:
    def __init__(self,net,eye):
        self.net,self.eye=net,eye
        self.packets=[]

    def __call__(self,eps,k,t,live,a,seed):
        if k==0:
            return
        group=dict(site=[],age=[],y=[],pred=[],scale=[])
        # Same small batches at all sites. The factual memory is immutable.
        for j in range(0,len(eps),2):
            sites=np.array([[r,P+fixed(eps[r],k)] for r in range(j,min(j+2,len(eps)))])
            with TR.autocast(DEV,self.net.cfg):
                x,key,raw,age,y=Eye.packet(self.net,a,t,live.book,sites,seed+813+j,49,check=False)
            with torch.autocast(DEV.type,enabled=False):
                read=torch.stack([self.eye(x,key,raw,age.long(),mode) for mode in OPTIONS],1)
            group["site"].append(k+sites[:,1]-P)
            group["age"].append((age>0).sum(-1).cpu().numpy())
            group["y"].append(y.cpu().numpy())
            group["pred"].append(read.cpu().numpy())
            group["scale"].append(self.eye.scale.expand(len(sites),-1).cpu().numpy())
        self.packets.append({name:np.concatenate(v) for name,v in group.items()})

    def finish(self,eps):
        all_arrays={k:np.stack([p[k] for p in self.packets],1) for k in self.packets[0]}
        assert all_arrays["y"].shape==(len(eps),15,49,2)
        assert all(np.isfinite(v).all() for v in all_arrays.values())
        all_arrays["maze"]=np.array([(e.shard,e.slot) for e in eps])
        return all_arrays


@torch.no_grad()
def main(count=96):
    net,eye,stamp=R.load(2500)
    eps=SEL.selected(D.load_split(net.cfg))
    start=time.monotonic()
    for off in range(0,count,4):
        p=DEST/f"g{off:02d}.npz"
        if p.exists():
            with np.load(p) as d:
                assert d["checkpoint"]==stamp
            continue
        subset=eps[off:off+4]
        call=Probe(net,eye)
        R.play(net,subset,"poor",call,skip_answers=True)
        R.pack(p,**call.finish(subset),checkpoint=stamp,temperature=net.cfg["fixation"]["predictive_eye"]["temperature"])
        print("held eye",off+len(subset),round(time.monotonic()-start,2),round(torch.cuda.max_memory_allocated()/2**30,2),flush=True)


def report():
    from scipy.special import softmax
    rows=[]
    signs={}
    for p in sorted(DEST.glob("g*.npz")):
        with np.load(p) as d:
            pred=d["pred"].astype(float)
            raw=d["y"].astype(float)
            y=raw-raw.mean(2,keepdims=True)
            scaled=y/d["scale"][:,:,None]
            best=scaled.sum(-1).max(-1)
            prob=softmax(pred.sum(-1)/float(d["temperature"]),axis=-1)
            gain=(prob[:,:,:,:,None]*y[:,:,None]).sum(3)
            score=(prob[:,:,:,:,None]*scaled[:,:,None]).sum((3,4))
            tv=np.abs(prob-prob[:,:,:1]).sum(-1)/2
            heads=pred.sum(-1).argmax(-1)
            for i in range(len(raw)):
                row={}
                def add(k,v):
                    z=np.asarray(v,dtype=float)
                    row[k]=(z.sum(),z.size)
                add("options_with_memory",d["age"][i]>0)
                add("offered",d["age"][i])
                add("max_credit",best[i])
                add("range_outcome",np.ptp(raw[i,:,:,0],axis=-1))
                add("range_detail",np.ptp(raw[i,:,:,1],axis=-1))
                for j,name in enumerate(OPTIONS):
                    add(name+".outcome",gain[i,:,j,0])
                    add(name+".detail",gain[i,:,j,1])
                    add(name+".combined",score[i,:,j])
                    add(name+".distance_to_normal",tv[i,:,j])
                    add(name+".different",heads[i,:,j]!=heads[i,:,0])
                    add(name+".tv_uniform",np.abs(prob[i,:,j]-1/49).sum(-1)/2)
                    add(name+".best",scaled[i,np.arange(15),heads[i,:,j]].sum(-1))
                    add(name+".mass",prob[i,:,j].max(-1))
                rows.append(row)
    assert len(rows)==96
    contrasts=[(name+"."+k+".gain","normal."+k,name+"."+k,"minus") for name in OPTIONS[1:] for k in ("combined","outcome","detail","best")]
    result=stats(rows,contrasts)
    save("eye_score",result)
    for k,v in result.items():
        if "combined" in k or k in ("off.different","max_credit","off.distance_to_normal","normal.tv_uniform","normal.outcome","normal.detail"):
            print(k,v)


if __name__=="__main__":
    if sys.argv[1]=="grade":
        report()
    else:
        assert GPU
        with runtime():
            main(int(sys.argv[1]))

