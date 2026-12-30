"""Bounded first interval. No full-run or motor entry point. Incomplete steps always replay from the last complete checkpoint."""
from startup import *
from dataclasses import fields
import world17 as W, eye17 as Eye, senses, time, os, resource, shutil
from saccade import predictive_eye as PE
from validated import pin

LIMIT=2500
SOURCES=("train17.py","startup.py","world17.py","senses.py","experience.py","drawing.py","relation17.py","eye17.py","run.sh")
SNAPS=(250,750,1250,1875,LIMIT)


def identity(cfg):
    # Capture the imported AP1.6 source stack in addition to this package.
    pin()
    provenance=TR.run_provenance(cfg)
    def add(p):
        provenance["source_sha256"][str(p.relative_to(ROOT))]=digest(p)
    for n in SOURCES:
        add(HERE/n)
    for path in (EX/"20261228_maze_clock",EX/"20261226_query_speed"):
        for n in path.glob("*.py"):
            add(n)
    for n in ("stable.py","ordered.py"):
        add(EX/"20261228_camera_world"/n)
    provenance["torch"]=str(torch.__version__)
    provenance["kernels"]=TR.pin_kernels()
    return provenance


def fingerprint(prov):
    return hashlib.sha256(json.dumps({k:v for k,v in prov.items() if k!="git_commit"},sort_keys=True).encode()).hexdigest()


def dump(obj,p):
    if shutil.disk_usage(p.parent).free < 5*2**30:
        raise RuntimeError("Less than 5 GiB disk space free")
    tmp=p.with_suffix(".part")
    with tmp.open("wb") as f:
        torch.save(obj,f)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(p)


def gradnet(net):
    modules=[net.belief.mixers,net.belief.recollection.q,net.belief.recollection.read,net.space,net.denoiser.place.question,net.perception]
    norms=[torch.stack([p.grad.detach().float().square().sum() for p in group.parameters() if p.grad is not None]).sum().sqrt() for group in modules]
    for q in net.belief.recollection.q:
        g=q.wish.weight.grad
        norms.append(g.view(q.H,q.D,-1)[:,:48].norm())
    return torch.stack(norms).tolist()


def to_device(v):
    if isinstance(v,torch.Tensor):
        return v.to(DEV)
    if isinstance(v,tuple):
        return tuple(to_device(u) for u in v)
    if hasattr(v,"__dataclass_fields__"):
        return type(v)(*(to_device(getattr(v,k.name)) for k in fields(v)))
    raise TypeError(type(v))


class Pilot:
    def __init__(self,cfg,split,prov,test=False):
        self.cfg,self.prov,self.test=cfg,prov,test
        self.net=W.model(cfg)
        self.d=cfg["data"]
        self.n=self.d["streams"]
        assert self.n==16 and cfg["implementation"]["pilot_updates"]==LIMIT
        assert self.d["chunk_steps"][0]==64 and LIMIT*T*self.n==cfg["p1"]["frames"]//10
        self.walks=senses.Walks(cfg,split)
        TR.set_reward_values(self.net,split["train"])
        self.opt=W.optimizer(self.net)
        self.eye=Eye.Lesson(cfg,self.net.denoiser.place.fields,small=test)
        self.live=W.initial(self.net,self.n)
        self.labels=torch.zeros(self.n,CAP,3,device=DEV)
        self.k=0

    def state(self):
        return dict(cfg=self.cfg,prov=self.prov,model=self.net.state_dict(),optimizer=self.opt.state_dict(),eye=self.eye.state(),
                    live=self.live,labels=self.labels,rng=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(),
                    k=self.k,walks=self.walks.src.state(),test=self.test)

    def restore(self,p):
        ck=torch.load(p,map_location="cpu",weights_only=False,mmap=True)
        assert fingerprint(ck["prov"])==fingerprint(self.prov) and self.cfg==ck["cfg"] and self.test==ck["test"]
        self.net.load_state_dict(ck["model"])
        self.opt.load_state_dict(ck["optimizer"])
        self.eye.load(ck["eye"])
        self.live=to_device(ck["live"])
        self.labels.copy_(ck["labels"])
        self.k=ck["k"]
        self.walks.src.load_state(ck["walks"])
        torch.set_rng_state(ck["rng"])
        torch.cuda.set_rng_state(ck["cuda"])
        print("restored exact boundary",self.k,flush=True)

    def short_state(self):
        return dict(model=self.net.state_dict(),eye=self.eye.eye.state_dict(),cfg=self.cfg,k=self.k,
                    prov=self.prov,labels=self.eye.labels,steps=self.eye.steps,test=self.test)

    def one(self):
        k=self.k
        assert k<LIMIT and (not self.test or k<22)
        start=time.monotonic()
        bundle=self.walks.next()
        chunk=bundle[0]
        assert chunk["valid"][:,P:].all()
        field=self.net.denoiser.place.fields
        field.watching=True
        rate=W.pace(self.opt,self.cfg,1000 if self.test else k)
        self.opt.zero_grad(set_to_none=True)
        boot=TR.bootstrap_rows(self.cfg,1,k)
        sites=Eye.sites(self.cfg,self.net,chunk,k)
        if self.test and k in (1,14,15,16,17):
            sites=PE.select_sites(chunk,self.net,P,16,np.random.default_rng(407+k))
        size=4 if self.eye.ready else self.eye.r["bootstrap_alternatives"]
        micro=self.d["accumulate_at_64"]
        logs,packets=[],[]
        branch_orders=[]
        for j,rows in enumerate(np.array_split(np.arange(self.n),micro)):
            part=slice(int(rows[0]),int(rows[-1])+1)
            t,y=senses.tensors(bundle,part)
            live=self.live.part(part)
            seed=57000013+61*k+j
            block=W.forward(self.net,t,live,seed,dual=True)
            z=W.terms(self.net,block,t,y,self.labels[part],boot[part],k,seed)
            loss=W.objective(self.net,z)/micro
            loss.backward()
            field.felt.clear()
            logs.append({name:v.detach() for name,v in z.items()})
            chosen=sites[np.isin(sites[:,0],rows)]-[rows[0],0]
            # Bound branch memory even if all rare-outcome sites occur in a single stream.
            for start_at in range(0,len(chosen),3):
                sub=chosen[start_at:start_at+3]
                packets.append(Eye.packet(self.net,block,t,live.book,sub,seed+start_at*908,size))
                branch_orders.append(len(sub))
            with torch.no_grad():
                live.accept(block,t)
                W.put_labels(self.labels[part],t,y)
                field.observe("notes",block.now.notes.detach().float())
            del z,loss,block
        field.publish()
        grad=gradnet(self.net) if k<5 or (k+1)%25==0 else None
        gn=float(torch.nn.utils.clip_grad_norm_(self.net.parameters(),self.cfg["optimizer"]["grad_clip"],error_if_nonfinite=True))
        watched=self.eye.learn(packets,17*k+1000008)
        self.opt.step()
        self.k+=1
        out=dict(step=self.k,frames=self.k*self.n*T,lr=rate,gn=gn,grad=grad,
                 **{name:float(torch.stack([u[name].float() for u in logs]).mean()) for name in logs[0]})
        out.update(eye=watched,steps=branch_orders,first=int(chunk["ts"][:,P].min()),max=int(chunk["ts"][:,P:].max()),
                   transitions=int(chunk["first"][:,P:].sum()),sigmas=self.net.harmoniser.log_sigma.exp().tolist(),
                   gpu_gib=torch.cuda.max_memory_allocated()/2**30,rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20)
        torch.cuda.synchronize()
        out["seconds"]=time.monotonic()-start
        return out


def note(folder,row,log):
    log.write(json.dumps(row,allow_nan=False)+"\n")
    log.flush()
    if row["step"]<=3 or row["step"]%25==0 or row["step"]==LIMIT or folder.name!="pilot":
        print(row["step"],*(f"{row[k]:.5g}" for k in ("g1","spatial_after","spatial_before","reward_forecast_1","gn","seconds","gpu_gib")),
              row["eye"] or "",flush=True)


def run(kind,split,cfg,prov):
    test=kind!="pilot"
    out=RUN/("dry" if test else "pilot")
    out.mkdir(exist_ok=True,parents=True)
    p=Pilot(cfg,split,prov,test)
    print("pilot" if not test else "disposable",fingerprint(prov),trainable(p.net),trainable(p.eye.eye),flush=True)
    path=out/"latest.pt"
    log=out/("resume.jsonl" if kind=="resume" else "train.jsonl")
    if kind=="resume" or (not test and path.exists()):
        p.restore(path)
        if not test:
            lines=log.read_text().splitlines()
            log.write_text("".join(line+"\n" for line in lines if json.loads(line)["step"]<=p.k))
    elif not test:
        assert not list(out.iterdir()),"Pilot output already exists. Never overwrite a result."
    if not test and p.k==0:
        dump(p.state(),path)
    with log.open("a" if not test else "w") as f:
        while p.k<(18 if test else LIMIT):
            row=p.one()
            note(out,row,f)
            if test:
                if p.k==15:
                    dump(p.state(),path)
                if p.k==16:
                    dump(p.state(),out/(kind+"16.pt"))
                if p.k==18:
                    dump(p.state(),out/(kind+".pt"))
            elif p.k in SNAPS or p.k%100==0:
                dump(p.state(),path)
                if p.k in SNAPS:
                    dump(p.short_state(),out/f"step{p.k:04d}.pt")
                print("committed boundary",p.k,flush=True)
    if not test:
        assert p.k==LIMIT and p.eye.ready
        print("Pilot complete. No continuation.",flush=True)


if __name__=="__main__":
    assert GPU and os.environ["MAMBA_DETERMINISTIC"]=="1"
    assert len(sys.argv)==2 and sys.argv[1] in ("dry","resume","pilot")
    torch.use_deterministic_algorithms(True)
    cfg=cfg17()
    prov=identity(cfg)
    if sys.argv[1]=="pilot":
        spec=json.loads((HERE/"launch.json").read_text())
        assert spec["authorized"]=="first checkpoint only" and spec["signature"]==fingerprint(prov)
        assert spec["updates"]==LIMIT and not spec["motor"]
    with runtime():
        run(sys.argv[1],D.load_split(cfg),cfg,prov)

