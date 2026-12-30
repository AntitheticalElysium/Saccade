"""Locked eye-only contrasts on a common experience tape. No world is trained in this program."""
from objective_base import *
from eye_capture30 import OUT,FIELDS,WINDOWS,SITES,TRAIN,HOLDOUTS
import eye_capture30 as data

SEEDS=(770,771,772)
KINDS=("predict","space","unpaired","distance")
ROWS=32
UPDATES=900
FEATURES=("x","key","raw","age")
OBS=("y","z","lag","pred","reward","site","scale","win","aim")


def concatenate(part,arm,keys,device="cpu",limit=None):
    count=(TRAIN if part=="train" else HOLDOUTS) if limit is None else limit
    names=data.names(part)
    metadata=[]
    arrays={}
    stamp=BASE["checkpoints"]["step2500.pt"] if arm=="original" else digest(OR/arm/"pilot/step2500.pt")
    for idx in range(0,count,4):
        fn=OUT/arm/part/f"group{idx:03d}.pt"
        sample=torch.load(fn,map_location="cpu",weights_only=False,mmap=True)
        assert sample["sha"]==stamp and sample["source"]==digest(Path(data.__file__))
        assert sample["maze"]==[e.key for e in names[idx:idx+4]]
        assert sample["temperature"]==cfg17()["fixation"]["predictive_eye"]["temperature"]
        metadata.extend(sample["maze"])
        for key in keys:
            t=sample[key]
            if key=="scale":
                t=t.expand(4,SITES,-1)
            t=t.flatten(0,1)
            if key not in arrays:
                arrays[key]=torch.empty((count*SITES,*t.shape[1:]),device=device,dtype=t.dtype)
            arrays[key][idx*SITES:(idx+4)*SITES].copy_(t)
    assert len(set(metadata))==count
    return arrays,metadata


def labels(batch):
    # Larger is better in each channel, anchored at the uniform expectation on this exact frame.
    spatial=-batch["z"][...,FIELDS.index("likelihood")].mean(-1,True)
    distance=-batch["z"][...,FIELDS.index("m")].mean(-1,True)
    y=torch.cat((batch["y"],spatial,distance),-1)
    return y-y.mean(1,True)


def directions(y):
    g=torch.Generator().manual_seed(81813)
    perm=torch.rand(y.shape[:2],generator=g).argsort(1).to(y.device)
    broken=y[:,:,2].gather(1,perm)
    out={"space":y[:,:,2],"distance":y[:,:,3],"predict":torch.zeros_like(broken),"unpaired":broken}
    return {k:torch.cat((y[:,:,:2],v[...,None]),-1) for k,v in out.items()}


def build(seed,fields,cfg,mean,std):
    torch.manual_seed(seed)
    net=Eye.Candidate(cfg,fields)
    old=net.head[-1]
    new=nn.Linear(old.in_features,3)
    nn.init.zeros_(new.weight)
    nn.init.zeros_(new.bias)
    net.head[-1]=new
    net.mean.copy_(mean.cpu())
    net.std.copy_(std.cpu())
    return net.to(DEV)


def rows(net,indices,data):
    return net(*(data[name][indices] for name in FEATURES))


def one(seed,kind,cfg,f,mean,std,x,y,test,n=UPDATES):
    net=build(seed,f,cfg,mean,std)
    initial={k:v.detach().clone().cpu() for k,v in net.state_dict().items()}
    rate=cfg["fixation"]["predictive_eye"]
    opt=torch.optim.AdamW(net.parameters(),lr=rate["lr"],weight_decay=rate["weight_decay"])
    draws=torch.randint(len(y),(n,ROWS),generator=torch.Generator().manual_seed(seed+117)).to(DEV)
    fingerprint=hashlib.sha256(draws.cpu().numpy().tobytes()).hexdigest()
    logs=[]
    for k,ix in enumerate(draws):
        yh=rows(net,ix,x)
        delta=yh-yh.mean(1,True)-y[ix]
        pieces=delta.square().mean((0,1))
        loss=pieces.sum()/2     # keep each original channel's coefficient identical
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn=torch.nn.utils.clip_grad_norm_(net.parameters(),rate["grad_clip"],error_if_nonfinite=True)
        opt.step()
        if k==0 or (k+1)%100==0:
            logs.append([k+1,*pieces.detach().tolist(),float(gn)])
    with torch.no_grad():
        net.eval()
        out=torch.cat([rows(net,i,test) for i in torch.arange(len(test["age"])).split(32)])
        assert torch.isfinite(out).all()
        if kind=="predict":assert not out[...,2].count_nonzero()
    return net,initial,logs,fingerprint,out.float().cpu().numpy()


def run(arm):
    assert GPU
    torch.use_deterministic_algorithms(True)
    torch.cuda.set_per_process_memory_fraction(.84)
    cfg=cfg17()
    # Use the actual common dimensions. No world activation is recomputed or trained.
    world=W.model(cfg)
    f=world.denoiser.place.fields
    del world
    d,trained=concatenate("train",arm,FEATURES+("y","z"),DEV)
    test,unseen=concatenate("dev",arm,FEATURES)
    assert not (set(trained)&set(unseen))
    # Keep test features on the CPU. A small gather for each held-out batch fits the same card.
    class To:
        def __init__(self,t):self.t=t
        def __getitem__(self,i):return self.t[i].to(DEV)
        def __len__(self):return len(self.t)
    test={k:To(x) for k,x in test.items()}
    mean=d["x"].float().mean((0,1))
    std=d["x"].float().std((0,1)).clamp_min(.02)
    y=labels(d)
    scale=y.square().mean((0,1)).sqrt()
    assert scale.min()>1.e-6 and torch.isfinite(scale).all()
    kinds=directions(y/scale)
    start=time.monotonic()
    logs=[]
    out=OUT/arm/"fits"
    out.mkdir(exist_ok=True)
    for seed in SEEDS:
        fixed=None
        for kind in KINDS:
            net,initial,loss,draw,answers=one(seed,kind,cfg,f,mean,std,d,kinds[kind],test)
            if fixed is not None:
                assert all(torch.equal(a,fixed[k]) for k,a in initial.items()) and draw==fixed_draw
            else:
                fixed,fixed_draw=initial,draw
            p=out/f"{kind}_{seed}"
            with p.with_suffix(".part").open("wb") as fp:
                np.savez(fp,seed=seed,arm=arm,kind=kind,logits=answers,scale=scale.cpu().numpy())
            p.with_suffix(".part").replace(p.with_suffix(".npz"))
            torch.save(net.state_dict(),p.with_suffix(".pt"))
            logs.append(dict(kind=kind,seed=seed,train=loss,draws=draw,seconds=time.monotonic()-start))
            print(seed,kind,loss[-1],round(time.monotonic()-start,2),flush=True)
            del net
    report("fit_"+arm,dict(scale=scale.cpu(),train=len(trained),held=len(unseen),updates=UPDATES,batch=ROWS,
                            paired_weights_and_draws=True,logs=logs,
                            peak_gib=torch.cuda.max_memory_allocated()/2**30))


if __name__=="__main__":
    run(sys.argv[1])
