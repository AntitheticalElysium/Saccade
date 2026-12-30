"""Re-use AP1.6's frozen visual test, including the noise draws and fitting only its diagnostic colour decoder.

The model is always frozen. Timing, rays and uncertainty come from the stored pre-observation estimates.
Instrument / trusted interventions change *past* geometry through t-1, then use the same learned one-step
forecast as the intact agent. Neither intervention receives the movement into the frame being judged.
"""
from startup import *
import time
from importlib.util import spec_from_file_location,module_from_spec
# Loader dependencies have several different modules named judge. Select this source by path.
spec=spec_from_file_location("ap16_picture_judge",EX/"20261225_grown_together/judge.py")
J=module_from_spec(spec)
spec.loader.exec_module(J)
assert J.M is M and J.TR is TR and J.D is D
import replay17 as R
import selection17 as SEL
import world17 as W
import relation17 as S
import metrics17 as score
import senses
from collections import defaultdict
from functools import lru_cache

assert Path(J.__file__).resolve()==EX/"20261225_grown_together/judge.py"
DEST=RUN/"pictures"
HIST=ROOT/"artifacts/saccade_ap16_maze/p1_world1"
LEVELS=8
NAMES=("own","none","no_direction","instrument","trusted")
COLUMNS=("id","time","kind","seen","offered","draws","reference","real_code")
MEASURE=("error","pure","pure_light","token")


@lru_cache(maxsize=1)
def frames():
    p=SEL.panel()
    events={}
    for g in range(96):
        ix=np.flatnonzero(p["cell_maze"]==g).reshape(-1,81)
        at=p["cell_t"][ix[:,0]]
        assert (at>=8).all() and np.all(p["cell_cell"][ix]==np.arange(81))
        tag=p["cell_label"][ix]
        kinds=np.select([tag==2,(tag==4)&(p["cell_angle"][ix]<30),tag==4,tag==1],[0,1,4,5],-1)
        # Independently sampled ordinary frames. The old selected panel need not describe a typical observation.
        # A visit chosen twice is scored once in each separate analysis.
        normal=np.random.default_rng([173141,g]).choice(np.arange(8,CAP),16,replace=False)
        events[g]=(np.r_[at,normal],np.concatenate([kinds,np.full((len(normal),81),-2)]))
    return events


@lru_cache(maxsize=1)
def samples():
    with np.load(SEL.ELIGIBLE) as f:
        times=f["rows"].astype(int)
        r,s,c=f["choices"].astype(int).T
    out=defaultdict(list)
    for row,u,v in zip(r,s,c):
        g,t,cell=times[row,:3]
        out[g,t,cell].append(81*u+v)
    return out


def offer(g,t,offered):
    index=samples()
    available=[]
    included=[]
    for cell in range(81):
        possible=index.get((g,t,cell),[])
        available.append(len(possible))
        included.append(sum(i in offered for i in possible))
    return np.array(available),np.array(included)


def noise(at,x0):
    """One copy per noise level. Keep J.draw's per-frame CUDA generator and three consecutive draws."""
    values=[]
    for t in at:
        gen=torch.Generator(device=DEV).manual_seed(int(t))
        values.append(tuple(torch.randn(x.shape[1:],device=DEV,generator=gen) for x in x0))
    k=LEVELS
    lam=torch.arange(k,device=DEV)
    sg=torch.full((len(at),k,9),7,dtype=torch.long,device=DEV)
    sg[:,:,-1]=lam
    inp=[]
    for x,groups in zip(x0,zip(*values)):
        w=(sg/k).view(*sg.shape,*([1]*(x.ndim-2)))
        inp.append(((1-w)*torch.stack(groups)[:,None]+w*x[:,None].float()).flatten(0,1).to(x.dtype))
    return tuple(inp),M.shortcut_code(sg.flatten(0,1),k.bit_length()-1,k)


def repeat(x):
    return x.repeat_interleave(LEVELS,0)


def errors(reader,real,v,true,out):
    def per(y,light):
        return (reader(y,light)-true[:,None]).square().mean(-1)
    p,lv=out[0][:,-1].float().unflatten(0,(-1,8)),out[2][:,-1].float().unflatten(0,(-1,8))
    err=per(p,v[:,None,None])
    return dict(error=err.mean(1),pure=err[:,0],pure_light=per(p[:,0:1],lv[:,0:1,None])[:,0],
                token=(p-real[:,None]).square().mean((1,3)))


def item(reader,percept,truth,world,at,kinds,seen,used):
    real=percept[0][:,-1].float()
    v=percept[2][:,-1].float()
    true=J.coarse(truth)
    base=(reader(real,v[:,None])-true).square().mean(-1)
    row=dict(id=np.broadcast_to(np.asarray(world)[:,None],kinds.shape),time=np.broadcast_to(np.asarray(at)[:,None],kinds.shape),
             kind=kinds,seen=seen,offered=used,draws=np.full_like(kinds,8),reference=base.cpu().numpy(),
             real_code=real.square().mean(-1).cpu().numpy())
    return row,(real,v,true)


def add(row,name,val):
    row.update({name+"."+k:x.cpu().numpy() for k,x in val.items()})


def compact(rows):
    return {k:np.concatenate([u[k].reshape(-1) for u in rows]) for k in rows[0]}


class Active:
    """Same questions, answer projection, keys and values as Draw, on a small subset of its queries."""
    def __init__(self,draw,ix,meta):
        self.m=draw.mem
        self.key=repeat(draw.key[ix])
        self.meta=repeat(meta)
        self.values=[repeat(draw.snapshot[i][ix]) for i in range(4)]
        self.done={}

    def __call__(self,i,x):
        if i//2 not in self.done:
            self.done[i//2]=self.m.retrieve(i//2,x[:,:,:81],self.key,self.values[i//2],self.meta)
        return self.m.inject(i,x,self.done[i//2])


def path_override(trajectory,when,source,step):
    """Relative pose through the previous historical position, then the intact one-step forecast."""
    prev=batch_take(trajectory,(when-1).clamp(0,CAP-1))
    old=batch_take(trajectory,source.clamp(0,CAP-1))
    if old.ndim==3:
        old=old[:,None]
    rx=S.relative(prev[:,:,None],old)
    c,s=rx[...,2].cos(),rx[...,2].sin()
    dx,dy,dc,ds=step[...,:4].unsqueeze(2).unbind(-1)
    return torch.stack([rx[...,0]+dx*c-dy*s,rx[...,1]+dx*s+dy*c,c*dc-s*ds,s*dc+c*ds],-1)


def intervention(draw,slot,index,when,pos,ref,rel,trajectory):
    """Both camera attention routes change. Leave the original scale estimates and all imagery fixed."""
    meta=draw.meta[slot[:,None],index].clone()
    near=pos[...,336:-3].unflatten(-1,(4,8))
    step=near[:,:,-1].clone()
    older=when[:,:,None]-(4-ids(4,when))
    new=path_override(trajectory,when,older,step)
    alt=pos.clone()
    alt[...,336:-3].unflatten(-1,(4,8))[...,:4]=new
    if trajectory is not None:
        # Keep the candidate set, availability and uncertainty exactly the same.
        dest=rel.clone()
        dest[...,:4]=path_override(trajectory,when,ref,step)
        points=draw.snapshot["points"][slot]
        directions=S.directions(points[:,None],dest[:,:,:,None])
        on=ids(directions.shape[-2],directions)>0
        meta[:,:,:-1,:4]=(directions*on[None,None,None,:,None]).flatten(2,3)
    return meta,alt


class Grader:
    def __init__(self,net,reader,offset,eps,names=NAMES,mode="poor",batch=3):
        self.net,self.reader,self.offset=net,reader,offset
        self.names,self.batch=names,batch
        self.paths={}
        for key in ("instrument","trusted"):
            q=[]
            for ep in eps:
                d,y,_=senses.tapes(ep,1,0,mode)
                q.append(y if key=="trusted" else senses.reference(d))
            self.paths[key]=torch.as_tensor(np.stack(q),device=DEV)
        self.data=[]

    def __call__(self,eps,k,t,live,a,seed):
        tasks=[]
        for i,e in enumerate(eps):
            at,kinds=frames()[self.offset+i]
            for j in np.flatnonzero((at>=k)&(at<k+T)):
                tasks.append((i,int(at[j]),kinds[j]))
        if not tasks:
            return
        draw=a.draw
        oldnum=draw.oldcell.shape[1]
        lag=draw.snapshot["lag"]
        born=t["ts"][:,P,None]-lag[:,P]
        dates=born[:,:oldnum]
        offered=(81*dates[:,:,None]+draw.oldcell[:,:,1:]).cpu().numpy()
        ok=draw.snapshot["mask"][:,:,:oldnum].cpu().numpy()
        # For the 65+ panel, no source can be in the current block of 64.
        for p in range(0,len(tasks),self.batch):
            small=tasks[p:p+self.batch]
            world,when,labels=zip(*small)
            w,times=np.asarray(world),np.asarray(when)
            slot=torch.as_tensor(w,device=DEV)
            at=torch.as_tensor(times-k+P,device=DEV)
            index=at[:,None]+ids(9,at)[None]-8
            def select(x):
                return x[slot[:,None],index]
            before=select(t["ts"])
            assert torch.equal(before[:,-1],torch.as_tensor(times,device=DEV))
            seen,used=map(np.stack,zip(*[offer(self.offset+i,v,set(offered[i,ok[i,v-k+P]].ravel())) for i,v in zip(w,times)]))
            x0=tuple(select(x) for x in a.x0)
            z,code=noise(times,x0)
            row,target=item(self.reader,x0,t["frames"][slot,at],w+self.offset,times,np.stack(labels),seen,used)
            mem=tuple(repeat(select(q)) for q in a.memory)
            prev,fix,episode,valid=(repeat(select(t[key])) for key in ("prev_action","fixation","episode","valid"))
            pose=select(a.pos)
            meta=select(draw.meta)
            rel=self.net.space(select(a.prior),draw.snapshot["ref"][slot,None],select(lag))
            for name in self.names:
                where,info=pose,meta
                if name in self.paths:
                    info,where=intervention(draw,slot,index,before,pose,born[slot],rel,self.paths[name][slot])
                elif name=="no_direction":
                    info=meta.clone()
                    info[...,:4]=0
                else:
                    assert name in ("none","own")
                read=None if name=="none" else Active(draw,slot,info)
                out=self.net.denoiser(z,code,prev,mem,fix,episode,valid,repeat(where),read)
                add(row,name,errors(self.reader,*target,out))
                del read,out
            self.data.append(row)


@torch.no_grad()
def parent_batch(net,cfg,eps,reader,g,check=False):
    """Use the original draw exactly. A read-only hook also collects predicted lighting."""
    e=eps[0]
    w,st=J.life(net,cfg,eps,[0,e.shard,e.slot])
    at,lab=frames()[g]
    c=w["c"]
    rows=[]
    for i in range(len(at)):
        times=at[i:i+1]
        stamp=torch.as_tensor(times,device=DEV)
        ids9=stamp[:,None]+ids(9,stamp)[None]-8
        x0=tuple(z[0,ids9] for z in w["P"].parts())
        blank=np.full(lab[i:i+1].shape,-1)
        row,target=item(reader,x0,c["frames"][0,stamp],np.full(len(stamp),g),times,lab[i:i+1],blank,blank)
        outputs=[]
        verify=check and i==0
        if verify:
            z,code=noise(times,x0)
        def capture(_,inputs,out):
            if verify:
                for local,official in zip(z,inputs[0],strict=True):
                    assert torch.equal(local,official)
                assert torch.equal(code,inputs[1])
            outputs.append(out)
        hook=net.denoiser.register_forward_hook(capture)
        try:
            literal=J.draw(net,cfg,w,st,int(times[0]))
        finally:
            hook.remove()
        assert len(outputs)==2
        for j,name in enumerate(("own","none")):
            assert torch.equal(outputs[j][0][:,-1].float(),literal[j])
            add(row,name,errors(reader,*target,outputs[j]))
        if verify:
            print("matched noise and inputs at all levels; AP1.6 scored by literal judge",flush=True)
        rows.append(row)
    h=net.outcome.features(w["before"][0],None)
    actual=c["reward"][0]
    prior=dict(group=np.array([e.shard,e.slot]),
               reward_logp=net.outcome.reward_logp(h,actual).float().cpu().numpy(),
               reward_prob=net.outcome.reward_logp(h,torch.ones_like(actual)).exp().float().cpu().numpy())
    return compact(rows),prior


@torch.no_grad()
def assess(who,amount=96,batch=1,offset=0):
    assert GPU and who in ("parent","poor","clean","good")
    if who=="parent":
        p=HIST/"ckpt_01.pt"
        ck=torch.load(p,weights_only=False,map_location="cpu",mmap=True)
        assert ck["state"]["frames"]==2560000
        cfg=ck["cfg"]
        net=M.M0(cfg).to(DEV)
        net.load_state_dict(ck["model"])
        net.eval().requires_grad_(False)
        step,stamp=1,digest(p)
    else:
        net,_,stamp=R.load()
        cfg=net.cfg
        step=4
    assert net.denoiser.k_max==8 and cfg["shortcut"]["context_signal"]==7
    s=D.load_split(cfg)
    seq=SEL.selected(s)
    start=time.monotonic()
    folder=DEST/who
    folder.mkdir(exist_ok=True,parents=True)
    p=folder/"reader.pt"
    with TR.autocast(DEV,cfg):
        if p.exists():
            data=torch.load(p,weights_only=False,map_location=DEV)
            assert data["stamp"]==stamp
            reader=J.Reader.__new__(J.Reader)
            reader.net,reader.error=data["net"],data["error"]
        elif who in ("clean","good"):
            data=torch.load(DEST/"poor"/"reader.pt",weights_only=False,map_location=DEV)
            assert data["stamp"]==stamp
            reader=J.Reader.__new__(J.Reader)
            reader.net,reader.error=data["net"],data["error"]
        else:
            reader=J.Reader(net,cfg,s["monitor"])
            torch.save(dict(net=reader.net,error=reader.error,stamp=stamp),p.with_suffix(".part"))
            p.with_suffix(".part").replace(p)
        print(who,stamp,"diagnostic reader",reader.error,flush=True)
        for first in range(offset,amount,step):
            eps=seq[first:min(first+step,amount)]
            path=folder/f"group{first:02d}.npz"
            if path.exists():
                with np.load(path) as record:
                    assert record["checkpoint"]==stamp and np.array_equal(np.unique(record["id"]),np.arange(first,first+len(eps)))
                continue
            if who=="parent":
                data,prior=parent_batch(net,cfg,eps,reader,first,check=first==0)
                R.pack(folder/f"reward{first:02d}.npz",**prior)
            else:
                names=NAMES if who=="poor" else ("own","none")
                callback=Grader(net,reader,first,eps,names,who,batch)
                R.play(net,eps,who,callback,skip_answers=True)
                data=compact(callback.data)
            assert len(data["id"])==len(eps)*64*81
            assert all(np.isfinite(v).all() for v in data.values())
            R.pack(path,**data,checkpoint=stamp)
            print(who,first+len(eps),round(time.monotonic()-start,1),"s",round(torch.cuda.max_memory_allocated()/2**30,2),"GiB",flush=True)


if __name__=="__main__":
    with runtime():
        for who in sys.argv[1].split(","):
            assess(who,*map(int,sys.argv[2:]))

