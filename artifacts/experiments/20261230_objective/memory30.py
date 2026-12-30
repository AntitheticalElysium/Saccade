"""Diagnostic exchange of Mamba's archived keys and contents only. Nothing is trained."""
from objective_base import *
from dataclasses import replace
from functools import lru_cache
import paired30 as PX, score17 as SC, experience as E

MODES=("foreign","redate","unbind")


def intervention(kind,check=False):
    orig=E.complete
    def replaced(*args,**kwargs):
        history=orig(*args,**kwargs)
        k,v=history.key,history.what
        count=k.shape[1]//82
        assert count*82==k.shape[1]
        if check:
            assert torch.equal(history.born[1:],history.born[:-1])
            assert torch.equal(history.now[1:],history.now[:-1])
        def switch(x):
            if kind=="foreign":
                return x.roll(1,0)
            moments=x[:,:count].roll(count//2,1)
            patches=x[:,count:].unflatten(1,(count,81)).roll(count//2,1).flatten(1,2)
            return torch.cat((moments,patches),1)
        key=k if kind=="unbind" else switch(k)
        val=switch(v)
        if check and count>1:
            assert not torch.equal(v,val)
            assert (kind=="unbind")==torch.equal(k,key)
            assert torch.equal(v[:,0],val[:,0].roll(-1,0) if kind=="foreign" else val[:,count//2])
        return replace(history,key=key,what=val)
    return patch.object(E,"complete",replaced)


def file(name,kind,e):
    return OR/name/"extra"/kind/f"{e.shard}-{e.slot}.npz"


@torch.no_grad()
def replay(name):
    eps=SEL.selected(D.load_split(cfg17()))
    net,eye,stamp=PX.load(name)
    start=time.monotonic()
    with PX.target(name):
        for i in range(0,len(eps),4):
            group=eps[i:i+4]
            assert len(set(int(D.episode_fields(e)["size"]) for e in group))==1
            baseline=[R.fetch(2500,"poor",e) for e in group]
            if i==0:
                real,_=R.play(net,group,"poor")
                for ref,test in zip(baseline,real,strict=True):
                    for col in ("ages","pair","rays","reward_logp","check"):
                        assert np.array_equal(test[col],ref[col]),col
                print(name,"nominal control exact",flush=True)
            for mode in MODES:
                if all(file(name,mode,e).exists() for e in group):continue
                with intervention(mode,i==0):
                    # Event hooks do not participate in prediction.
                    changed,_=R.play(net,group,"ordinary")
                for e,base,item in zip(group,baseline,changed,strict=True):
                    assert np.array_equal(item["check"][:8],base["check"][:8])
                    assert not np.array_equal(item["check"][8:],base["check"][8:])
                    R.pack(file(name,mode,e),**item,checkpoint=stamp)
            print(name,i+4,round(time.monotonic()-start,2),flush=True)


def grade(name):
    eps=SEL.selected(D.load_split(cfg17()))
    rows=[]
    keys=[f"age.{age}.post.{unit}" for age in (1,4,16,64,256) for unit in ("m","deg","nll")]
    keys+=["pair.late","pair.revision","outcome.reward_nll","ray.post.hit"]
    with PX.target(name):
        for i,e in enumerate(eps):
            one={}
            original=R.fetch(2500,"poor",e)
            for mode in ["poor","off","shuffle","moments",*MODES]:
                if mode in MODES:
                    with np.load(file(name,mode,e)) as z:data=dict(z)
                else:
                    data=R.fetch(2500,mode,e)
                assert original["checkpoint"]==data["checkpoint"]
                v=SC.samples(e,i,"poor",data)
                for k in keys:one[mode+"."+k]=v[k]
            rows.append(one)
    contrast=[(mode+"_cost."+k,mode+"."+k,"poor."+k,"minus") for mode in ("off","moments","shuffle",*MODES) for k in keys]
    result=SC.stats(rows,contrast)
    report("retrieval_"+name,result)
    for mode in ("off","moments","shuffle",*MODES):
        print(name,mode,*[[round(result[mode+"_cost.age."+str(age)+".post.m"][v],5) for v in ("mean","lo","hi")] for age in (64,256)])


if __name__=="__main__":
    if sys.argv[1]=="grade":
        for n in sys.argv[2:]:grade(n)
    else:
        assert GPU
        with runtime():
            for n in sys.argv[2:]:replay(n)

