"""TRAIN-only scale and route audit. Check the original computations at real ages with real sensory histories."""
from objective_base import *
import lesson30 as L
import gc
DATES=(0,1,3,7,11,14)


@torch.no_grad()
def history(net,eps,idx,mode):
    cfg=net.cfg
    live=W.initial(net,len(eps))
    ledger=torch.zeros(len(eps),CAP,3,device=DEV)
    gen=rng(171717+idx)
    for j in range(max(DATES)+1):
        t,y=senses.tensors(senses.recorded(eps,T*j,mode,seed=30301))
        seed=810000+idx*1000+40*j
        yield j,t,y,live,ledger,seed
        with TR.autocast(DEV,cfg):
            a=W.forward(net,t,live,seed)
            M.place_context(net.denoiser,a.x0,t["prev_action"],a.memory,t["fixation"],t["episode"],t["valid"],a.pos,a.draw,cfg,gen)
            live.accept(a,t)
            W.put_labels(ledger,t,y)
            del a


def norm2(loss,parents,keep=True):
    g=torch.autograd.grad(loss,parents,retain_graph=keep,allow_unused=True)
    return sum((v.float().square().sum() for v in g if v is not None),loss.new_zeros(()))


def compare(v):
    a=v["center"]
    b=v["mse"]
    return math.sqrt(sum(a)/sum(b))


def calibrate(net,eps):
    rows=[]
    net.eval().requires_grad_(False)
    for i in range(12):
        for j,t,y,live,ledger,seed in history(net,eps[2*i:2*i+2],i,("poor","good","clean")[i%3]):
            if j not in DATES: continue
            with torch.no_grad():
                a=W.forward(net,t,live,seed)
                lag,refs,target,ok=L.targets(t,y,a.refs,ledger,net.cfg["ap17"]["references"],rng(seed+110))
            p=[a.prior[:,P:].detach().requires_grad_(),a.state.detach().requires_grad_()]
            with TR.autocast(DEV,net.cfg):
                v=[L.components(net,x,refs,lag,target)[0] for x in p]
                agg={kind:sum(L.reduce(z[kind],ok) for z in v)/2 for kind in ("center","mse","spread","angle")}
                sig={k:float(norm2(w,p)) for k,w in agg.items()}
                rows.append(dict(stream=i,block=j,**sig))
            del a,p,v,agg
        print("start",i,len(rows),flush=True)
    by={k:[r[k] for r in rows] for k in ("center","mse")}
    gain=compare(by)
    out=dict(gain=gain,rows=rows,walks=[e.key for e in eps[:24]],formula="sqrt(sum of SSEs of dL_student_mean/dstate over sum of SSEs of dL_mse/dstate)")
    report("calibration",out)
    print("gain",gain)
    return gain


def score(net,t,y,a,ledger,seed,update,gain):
    lag,ref,target,ok=L.targets(t,y,a.refs,ledger,net.cfg["ap17"]["references"],rng(seed+110))
    dest=(a.prior[:,P:],a.state)
    with TR.autocast(DEV,net.cfg):
        pairs=[L.components(net,x,ref,lag,target) for x in dest]
        z=[r[0] for r in pairs]
        for piece in z:
            assert torch.equal(piece["joint"],piece["private"])
        unit=lambda x:sum(L.reduce(p[x],ok) for p in z)*net.cfg["ap17"]["spatial_weight"]/2.
        agg={k:unit(k) for k in z[0]}
        agg.update(matched=agg["mse"]*gain,original=agg["joint"]+agg["angle"],split=agg["mse"]*gain+agg["private"]+agg["angle"])
        # Measured on the identical age draws. These labels do not influence the forward pass.
        ranges={"local":lag<=4,"middle":(lag>=5)&(lag<=63),"far":lag>=64,"remote":lag>=256}
        for name,take in ranges.items():
            for k in ("center","mse","spread","angle","directional","concentration"):
                agg[name+"."+k]=sum(L.reduce(v[k]*take,ok) for v in z)*net.cfg["ap17"]["spatial_weight"]/2.
        # The same raw prior/state as the full loss. Values include sampling frequency.
        before={k:float(norm2(v,dest).sqrt()) for k,v in agg.items()}
        raw={k:float(norm2(v,tuple(x[3] for x in pairs)).sqrt()) for k,v in agg.items() if k.startswith(("local.","far.","remote."))}
        valid=(lag>=256)
        for label,v in (("local",lag<=4),("far",lag>=64),("middle",(lag>=5)&(lag<=63)),("remote",valid)):
            before[label+".count"]=int(v.sum())
        boot=np.array([False,True])
        all_z=W.terms(net,a,t,y,ledger,boot,update,seed)
        whole=W.objective(net,all_z)
        torch.testing.assert_close((all_z["spatial_before"]+all_z["spatial_after"])*.09,agg["original"],atol=2.e-6,rtol=1.e-6)
        base=whole-.09*(all_z["spatial_before"]+all_z["spatial_after"])
    b=net.belief
    groups={"four":b.mixers[3].core.in_proj.weight,"six":b.mixers[5].core.in_proj.weight,"sensor":b.outcome_in.weight,
            "ask":b.recollection.q[0].wish.weight,"last":net.space.out[-1].weight,"trunk":net.space.now.weight}
    subset=["local.center","far.center","local.mse","far.mse","local.angle","far.angle",
            "original","center","spread","angle","split","matched","private"]
    vec={}
    for k,w in [(s,agg[s]) for s in subset]+[("world",base)]:
        g=torch.autograd.grad(w,tuple(groups.values()),retain_graph=True,allow_unused=True)
        vec[k]={s:v.detach().float() if v is not None else torch.zeros_like(tensor) for (s,tensor),v in zip(groups.items(),g)}
    layers={}
    for name in groups:
        get=lambda k:vec[k][name]
        cosine=lambda x,y:float(torch.nn.functional.cosine_similarity(get(x).reshape(-1),get(y).reshape(-1),dim=0,eps=1.e-20))
        parts={k:float(get(k).norm()) for k in vec}
        parts["cos_original_world"]=cosine("original","world")
        parts["cos_split_world"]=cosine("split","world")
        parts["cos_center_near_far"]=cosine("local.center","far.center")
        parts["cos_mse_near_far"]=cosine("local.mse","far.mse")
        assert name=="last" or parts["private"]==0.,(name,parts["private"])
        layers[name]=parts
    assert float(vec["private"]["last"][4:7].norm())>0 and float(vec["private"]["last"][:4].norm())==0
    # Release every retained checkpoint graph, without an optimizer step.
    whole.backward()
    net.zero_grad(set_to_none=True)
    return dict(state=before,raw=raw,layers=layers)


def trace(net,eps,update,gain,limit=6):
    # eval keeps the standardizers and running loss scales fixed. No parameter update.
    out=[]
    net.requires_grad_(True).eval()
    net.denoiser.checkpoint=False
    for i in range(limit):
        ep=eps[2*i:2*i+2]
        mode=("poor","good","clean")[i%3]
        for j,t,y,live,ledger,seed in history(net,ep,i,mode):
            if j not in (7,14):continue
            net.train()
            net.harmoniser.eval()
            net.denoiser.checkpoint=True
            torch.manual_seed(777+i*16+j)
            a=W.forward(net,t,live,seed,dual=True)
            # TF sensors and native clips, no generated evidence. Fixed branch cadence.
            rec=score(net,t,y,a,ledger,seed,update,gain)
            out.append(dict(group=i,block=j,mode=mode,**rec))
            del a
            net.eval()
            gc.collect()
            print("grad",update,i,j,rec["layers"]["four"]["original"],rec["layers"]["four"]["split"],torch.cuda.max_memory_allocated()/2**30,flush=True)
    return out


if __name__=="__main__":
    torch.use_deterministic_algorithms(True)
    assert GPU
    eps=D.load_split(cfg17())["train"][:24]
    with runtime():
        if sys.argv[1]=="scale":
            calibrate(original(0),eps)
        else:
            gain=json.loads((O/"calibration.json").read_text())["gain"]
            for k in map(int,sys.argv[1:]):
                report(f"pressure_{k}",trace(original(k),eps,k,gain))

