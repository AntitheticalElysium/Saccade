"""The AP1.7 pilot. Same camera model, sensory and predictive tasks as AP1.6.
Forward inputs and spatial targets are separate. No instructor, positions, maps or identities."""
from dataclasses import dataclass,fields
from types import MethodType
from startup import *
import senses, experience as E, relation17 as S, drawing as G


def model(cfg,seed=1):
    torch.manual_seed(seed)
    net=M.M0(cfg)
    net.denoiser.checkpoint=True
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(171731)
        net.denoiser.place=G.Picture(cfg,net.denoiser.place)
        net.belief.recollection=E.Inquiry(cfg,net.denoiser.place.fields)
        net.space=S.Spatial()
    net.denoiser.past_angles=MethodType(S.past_angles,net.denoiser)
    return net.to(DEV)


def optimizer(net):
    cfg=net.cfg
    groups=net.param_groups()
    head={id(x) for x in net.space.parameters()}
    for g in list(groups):
        old=g["params"]
        g["params"]=[x for x in old if id(x) not in head]
        new=[x for x in old if id(x) in head]
        if new:
            groups.append(dict(g,params=new,lr_scale=cfg["ap17"]["head_scale"]))
    o=cfg["optimizer"]
    return torch.optim.AdamW(groups,lr=o["lr"],betas=tuple(o["betas"]),eps=o["eps"])


@dataclass
class Live:
    book:E.Rows
    carry:tuple
    cache:torch.Tensor
    record:torch.Tensor

    def part(self,i):
        return Live(self.book.part(i),M.carry_rows(self.carry,i),self.cache[i],self.record[i])

    def accept(self,new,t):
        E.commit(self.book,new.now,t["ts"][:,P:],t["valid"][:,P:])
        M.carry_put(self.carry[:-1],slice(None),new.carry[:-1])
        self.cache.copy_(new.cache)
        self.record.copy_(new.record)


def initial(net,b):
    return Live(E.blank(net,b,DEV),net.belief.initial(b,DEV),torch.zeros(b,P+1,256,device=DEV),net.record.zero(b,DEV))


def duplicate(c):
    return type(c)(*(torch.cat([getattr(c,a.name)]*2,0) for a in fields(c)))


def integrate(net,pc,t,rst,carry,cache,dual):
    # AP1.6: one Mamba pass with two encoder gradient routes. Neither sees an
    # unobserved command at the percept state where the spatial estimate is made.
    r=slice(P,None)
    b=net.belief
    size=len(t["ts"])
    fresh=t["first"][:,r]
    seq=fresh.long().cumsum(1).repeat_interleave(2,1)
    if dual:
        pc=M.Percept(*(torch.cat([x,x.detach()]) for x in pc.parts()),torch.cat([pc.fix]*2))
        carry=tuple(map(duplicate,carry))
    twice=lambda x: torch.cat([x,x]) if dual else x
    em=b.percept_embed(pc,twice(rst))
    x=b.tokens(em,*(twice(t[k][:,r]) for k in ("reward","terminated","action")),twice(senses.felt(t["felt"][:,r])))
    ys,after=b(x,carry,twice(seq),fresh=twice(fresh))
    nxt=ys[:,1::2]
    pred=torch.cat([twice(cache).to(nxt.dtype),nxt[:,:-1]],1)*(~twice(t["first"]))[...,None]
    if dual:
        after=M.carry_rows(after,slice(0,size))
    z=size if dual else 0
    return pred[:size],nxt[:size],ys[:size,::2],after,em[z:],pred[z:]


@dataclass
class Block:
    prior:torch.Tensor
    state:torch.Tensor
    refs:torch.Tensor
    carry:tuple
    cache:torch.Tensor
    record:torch.Tensor
    now:E.Rows
    x0:tuple
    memory:tuple
    pos:torch.Tensor
    draw:object
    em:torch.Tensor
    detached_prior:torch.Tensor
    before:tuple
    rst:torch.Tensor
    pc:object


def dice(seed):
    return torch.Generator(device=DEV).manual_seed(int(seed))


def forward(net,t,live,seed,test="normal",dual=False,spatial="model",extra=None):
    # The only accepted public sensor contract. No training labels or simulator pose.
    assert set(t)==set("frames action prev_action reward terminated first episode valid fixation ts world felt range".split())
    cfg=net.cfg
    mem=net.denoiser.place
    f=mem.fields
    first,fix=t["first"],t["fixation"]
    L=first.shape[1]
    with TR.autocast(DEV,cfg):
        pc=net.perception(t["frames"][:,P:],fix[:,P:])
        with torch.no_grad():
            pp=net.perception(t["frames"][:,:P],fix[:,:P])
            rin,rst=net.record.scan(torch.cat((pp.p,pc.p.detach()),1),first,live.record)
            record=rst[:,L-P-1].clone()
            if GPU:
                rin,rst=rin.bfloat16(),rst.bfloat16()
            rst=rst[:,P:].contiguous()
            E.settle(live.book,f,t,net.outcome.surprise(live.cache[:,-1],t["reward"][:,P],t["terminated"][:,P]))
        past=E.complete(f,live.book,t,net.belief.recollection,test)
        carry=(*live.carry[:-1],past)
        prior,nxt,state,new,em,pd=integrate(net,pc,t,rst,carry,live.cache,dual)
        cache=torch.cat([prior[:,-P:],nxt[:,-1:]],1).detach().float()
        x0=tuple(torch.cat([a,b.detach()],1) for a,b in zip(pp.parts(),pc.parts()))
        memory=net.belief.memory(prior),rin
        with torch.no_grad():
            refs=torch.cat([live.book.belief(f).float(),state.detach().float()],1)
            pose=S.start(net,state,t,refs)
            surprise=net.outcome.surprise(prior[:,P:],t["reward"][:,P:],t["terminated"][:,P:])
            now=E.capture(f,pc,t,state,pose,surprise)
            temporal=S.nearby(net,prior,t,refs)
            pos=S.camera(t,temporal)
        draw=G.Draw(net,live.book,now,t,prior,dice(seed+302),spatial,extra)
    return Block(prior,state,refs,new,cache,record,now,x0,memory,pos,draw,em,pd,carry,rst,pc)


def predict(net,t,block,bootstrap,update):
    hid=[]
    per=M.shortcut_loss(net.denoiser,block.x0,t["prev_action"],block.memory,t["fixation"],t["episode"],t["valid"],block.pos,net.cfg["shortcut"],
                        torch.as_tensor(bootstrap,device=DEV),update>=net.cfg["shortcut"]["bootstrap_start"],place=block.draw,hidden=hid)
    return per[:,P:].mean(),hid


def terms(net,block,t,labels,pastlabels,bootstrap,update,seed):
    model,cfg=net,net.cfg
    L=t["ts"].shape[1]
    first,fix=t["first"],t["fixation"]
    Pc,b_pred,b_pred_d,emb_d=block.pc,block.prior,block.detached_prior,block.em
    with TR.autocast(DEV,cfg):
        pose=S.teach(net,block.state,block.prior,t,labels,block.refs,pastlabels,cfg["ap17"]["references"],dice(seed+110))
        g1,hid=predict(net,t,block,bootstrap,update)
        # This section is the unchanged AP1.6 pixel, motion, outcome and forecast scoring.
        t=dict(t,position=block.pos)

        bp, cells = b_pred[:, P:], M.window(fix[:, P:])
        pix = M.cell_pixels(M.crop(t["frames"][:, P:], fix[:, P:]))
        vs = Pc.v.detach()                                               # the scale's lighting input (the mean never reads it)
        mt, st = model.pixels(model.tsp.predict(bp, Pc.p, Pc.v, cells), vs, cells)   # G2: the mean by squared
        mr, sr = model.pixels(model.tsp.reconstruct(Pc.g, Pc.v, cells), vs, cells)   # error, the scale by the NLL at the
        y = pix.float() / 127.5 - 1                                                  # detached mean (Stirn et al. 2023)
        tsp, rec = (mt.float() - y).square().mean(), (mr.float() - y).square().mean()
        noise = M.pixel_nll(mt.detach(), st, pix).mean() + M.pixel_nll(mr.detach(), sr, pix).mean()
        tok, ramp = hid                                                  # the movement head (AGENT.md decision 6 item 8):
        ok = t["valid"][:, P:-1] & t["valid"][:, P + 1:] & ~first[:, P + 1:]   # command at t -> the sensed motion into
        motion = SP.motion(t["position"])                                # t + 1, given the one into t; each frame weighted by
        ce = model.movement(tok[:, P:-1].detach()[ok], t["action"][:, P:-1][ok], motion[:, P:-1][ok], motion[:, P + 1:][ok])   # its
        movement = (ce * ramp[:, P:-1][ok]).sum() / ramp[:, P:-1][ok].sum().clamp(min=1e-6)
        distance = (model.distance(Pc.p.detach()) - SP.point(t["position"])[:, P:, :, 3].clamp(min=1e-3).log()).square().mean()
        nf = ~first[:, P:] & t["valid"][:, P:]
        r = t["reward"][:, P:][nf]
        alive = (~t["terminated"][:, P:][nf]).float()
        end = lambda h: F.binary_cross_entropy_with_logits(model.outcome.cont_logit(h, r).float(), alive)
        h = model.outcome.features(b_pred_d[:, P:], emb_d)[nf]
        ha = model.outcome.features(b_pred_d, None)                      # the forecasts: before the frame's percept
        hf = ha[:, P:][nf]
        ahead = {1: -model.outcome.reward_logp(hf, r).mean()}            # Dreamer 4 MTP (Eq. 9): frame t's reward from the
        seg = first.long().cumsum(1)                                     # belief predicted before frame t - d + 1 (prefix
        for d in range(2, len(model.outcome.ahead) + 2):                 # rows: the cache, detached), only when no episode
            s = slice(P - d + 1, L - d + 1)                              # starts in [t - d + 1, t]
            ok = nf & (seg[:, P:] == seg[:, s]) & ~first[:, s] & t["valid"][:, s]
            ahead[d] = -model.outcome.ahead_logp(ha[:, s][ok], t["reward"][:, P:][ok], d).mean() if ok.any() else ha.sum() * 0
        terms = {"g1": g1, "tsp": tsp, "rec": rec, "reward": -model.outcome.reward_logp(h, r).mean(), "cont": end(h),
                 "cont_forecast": end(hf), **{f"reward_forecast_{d}": v for d, v in ahead.items()},   # each logged; the
                 "reward_forecast": ahead[1] + sum(v for d, v in ahead.items() if d > 1) / len(model.outcome.ahead),   # group
                 "movement": movement, "distance": distance, "noise": noise}                   # takes distance 1 whole, the others as one term
    terms.update(spatial_before=pose[0],spatial_after=pose[1])
    return {k:v.float() for k,v in terms.items()}


def objective(net,z):
    world=net.harmoniser(TR.groups(z))+z["noise"]+z["movement"]+z["distance"]
    return world+net.cfg["ap17"]["spatial_weight"]*(z["spatial_before"]+z["spatial_after"])/2


def put_labels(ledger,t,y):
    b=ids(len(y),y)[:,None]
    ledger[b,t["ts"][:,P:]]=y[:,P:]


def pace(opt,cfg,update):
    value=TR.lr_factor(update*1024,cfg)*cfg["optimizer"]["lr"]
    for g in opt.param_groups:
        g["lr"]=value*g["lr_scale"]
    return value
