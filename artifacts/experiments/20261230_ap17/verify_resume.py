"""Compare a two-process resume including an episode transition and a live candidate learner."""
from startup import *
from dataclasses import fields
import world17
import hashlib


def compare():
    folder=RUN/"dry"
    runs=[torch.load(folder/(tag+".pt"),weights_only=False,map_location="cpu",mmap=True) for tag in ("dry","resume")]
    stats=dict(tensors=0,elements=0,max_difference=0.,mismatches=0,examples=[])
    def walk(a,b,path="root"):
        assert type(a)==type(b),path
        if isinstance(a,torch.Tensor):
            stats["tensors"]+=1
            stats["elements"]+=a.numel()
            if not torch.equal(a,b):
                err=float((a.double()-b.double()).abs().max())
                stats["mismatches"]+=1
                stats["max_difference"]=max(err,stats["max_difference"])
                if len(stats["examples"])<5:
                    stats["examples"].append((path,err))
        elif isinstance(a,(list,tuple)):
            for j,(i,k) in enumerate(zip(a,b,strict=True)):
                walk(i,k,f"{path}.{j}")
        elif isinstance(a,dict):
            assert a.keys()==b.keys(),path
            for j in a:
                walk(a[j],b[j],f"{path}.{j}")
        elif hasattr(a,"__dataclass_fields__"):
            for field in fields(a):
                walk(getattr(a,field.name),getattr(b,field.name),f"{path}.{field.name}")
        else:
            assert a==b,path
    walk(*runs)
    a,b=[list(map(json.loads,(folder/name).read_text().splitlines())) for name in ("train.jsonl","resume.jsonl")]
    assert len(a)==18 and [r["step"] for r in b]==[16,17,18]
    keys=set(b[0])-{"seconds","gpu_gib","rss_gib"}
    stats["training_records"]=[all(i[k]==j[k] for k in keys) for i,j in zip(a[-3:],b)]
    stats["resets"]=sum(r["transitions"] for r in b)
    stats["peak_training_gib"]=max(i["gpu_gib"] for i in a+b)
    stats["peak_host_gib"]=max(i["rss_gib"] for i in a+b)
    stats["seconds_plain"]=float(np.mean([i["seconds"] for i in a if i["eye"] is None and i["step"]>2]))
    stats["seconds_with_eye"]=float(np.mean([i["seconds"] for i in a if i["eye"] is not None and i["step"]>2]))
    stats["signature"]=hashlib.sha256(json.dumps({k:v for k,v in runs[0]["prov"].items() if k!="git_commit"},sort_keys=True).encode()).hexdigest()
    print(stats)
    save("resume",stats)
    assert not stats["mismatches"] and all(stats["training_records"])


if __name__=="__main__":
    compare()
