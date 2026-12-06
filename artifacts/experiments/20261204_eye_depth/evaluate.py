"""Own-history behavioral comparison with the full predictive eye."""
import argparse
from contextlib import ExitStack
import importlib
import json
import sys

import numpy as np
import torch

ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
D = importlib.import_module("artifacts.experiments.20261204_eye_depth.depth")
V = importlib.import_module("artifacts.experiments.20261204_eye_overhead.early_eval")
PF = importlib.import_module("artifacts.experiments.20261204_eye_depth.prefill")
R, A, Z, S, DEV = V.R, V.A, V.Z, V.S, V.DEV
NAMES = ("chooser", "joint_a", *D.ARMS)


class TappedEye:
    def __init__(self, model, heads, stack):
        self.heads = heads
        self.taps = {}
        self.j = NAMES.index("d2_prev") if "d2_prev" in NAMES else None
        self.oracle = []
        self.angle = PF.angles(model.denoiser,DEV)
        self.rotary = self.angle.unsqueeze(-3).cos(),self.angle.unsqueeze(-3).sin()

        def capture(depth):
            def hook(_, args, out):
                if out[0].shape[1] == 1:
                    self.taps[depth] = out[0]
            return hook

        for depth, blk in enumerate(model.denoiser.blocks[:4], 1):
            handle = blk.register_forward_hook(capture(depth))
            stack.callback(handle.remove)

    def warm(self, model, x, code, prev, mem, fix, fine):
        if self.j is None:
            return
        i = slice(self.j, None, len(NAMES))
        den = model.denoiser
        sub = lambda z: z[i].contiguous()
        field = D.prefix(den, tuple(sub(z) for z in x), sub(code), sub(prev),
                         tuple(sub(z) for z in mem), sub(fix), 2)[0][0]
        self.previous = D.previous(den, field, sub(fine), sub(fix))

    def pick(self, prob, model, inputs, code, prev, mem, fix, cache):
        den = model.denoiser
        fields = {}
        taps = self.taps.copy()
        for i, name in enumerate(NAMES[2:], 2):
            sub = lambda z: z[i::len(NAMES)].contiguous()
            mm = tuple(sub(z) for z in mem)
            if name in (*D.DEEP,"d8_native"):
                depth = int(name[1])
                p,_,v = (sub(z) for z in inputs)
                vals = PF.static(den,p,v,mm[1],sub(code),sub(prev),depth)
                pos = torch.full((),float(cache["t"]),device=DEV)
                field = PF.look(den,depth,vals,self.angle,mm,pos,self.rotary if name=="d8_native" else None)
            elif "_empty" in name:
                nohist = dict(t=cache["t"], kv=[(None,None)]*len(cache["kv"]))
                field = D.prefix(den, tuple(sub(z) for z in inputs), sub(code), sub(prev), mm,
                                 sub(fix), int(name[1]), nohist)[0][0]
            else:
                field = D.local(den, sub(taps[int(name[1])]))
            if name == "d2_prev":
                self.last = field
            fields[name] = field if name=="d8_native" else D.features(field,mm,self.previous if name=="d2_prev" else None)
        with torch.autocast(DEV.type, enabled=False):
            self.oracle.append(prob.clone().reshape(-1,len(NAMES),R.WIDTH))
            for i, name in enumerate(NAMES[2:], 2):
                head, mu, std, temp = self.heads[name]
                prob[i::len(NAMES)] = D.F.policy(head((fields[name].half().float()-mu)/std), "joint", temp)
        return prob

    def write(self, model, fine, fix):
        if self.j is None:
            return
        i = slice(self.j, None, len(NAMES))
        self.previous = D.previous(model.denoiser, self.last, fine[i].contiguous(), fix[i].contiguous())


@torch.no_grad()
def collect(model, cfg, teacher, heads, group, smoke=False):
    eps, start, anchors, length = R.panel(cfg, group)
    limit = 5 if smoke else len(eps)
    length = 8 if smoke else length
    parts = []
    for i in range(0, limit, 5):
        ids = np.arange(i, min(i + 5, limit))
        with ExitStack() as stack:
            state = TappedEye(model, heads, stack)
            tape=R.run_batch(model, cfg, teacher, R.heads(), eps, ids, start[ids], anchors[ids],
                             length, ("chooser",)+("joint_a",)*(len(NAMES)-1), None, smoke,
                             tiles=True, policy_state=state)
            tape["teacher_same_state"]=torch.stack(state.oracle,1).cpu().numpy()
            parts.append(tape)
        print(group, int(ids[-1])+1, limit, flush=True)
    return dict(**{k:np.concatenate([p[k] for p in parts]) for k in parts[0]}, names=np.array(NAMES),
                start=start[:limit], anchor=anchors[:limit], sources=np.array([R.episode_id(ep) for ep in eps[:limit]]))


def report(z):
    n, length = z["reward"].shape
    boot = A.P(np.arange(n))
    anchor = z["anchor"][:,None] == z["start"][:,None] + np.arange(length)
    flags = {"all": np.ones((n,length), dtype=bool), "negative": z["reward"] < R.RISK, "anchor":anchor}
    out = {"predictions": {}, "following": {}}
    for name in NAMES:
        out["predictions"][name] = {
            ref:Z.stats(Z.difference(Z.forecasts(z,name),Z.forecasts(z,ref)),flags,boot)
            for ref in ("joint_a","d1","d4_empty") if ref in NAMES}
    land, _, valid, hit = S.follow_data(z)
    world, vis, cover = A.entities(z, ("zombies","skeletons"))
    ctl = z["look"][:,:-1,0].astype(int)
    motion = abs(np.diff(world,axis=1)).sum(-1)==1
    rare = vis[:,:-1] & vis[:,1:] & motion & A.actual(cover[:,:-1],ctl) & ~A.actual(cover[:,1:],ctl)
    targets = (z["policy"][:,1:,:,None,:]*cover[:,1:,None]).sum(-1)
    for trait, score, support in (("water",hit,valid&(land==3)),("hostile",targets,rare)):
        out["following"][trait] = {name: A.summary(score[:,:,i],support,boot) for i,name in enumerate(NAMES)}
        for ref in ("joint_a","d1","d2","d4_empty"):
            if ref not in NAMES:
                continue
            j = NAMES.index(ref)
            out["following"][trait][f"vs_{ref}"] = {
                name:A.summary(score[:,:,i]-score[:,:,j],support,boot) for i,name in enumerate(NAMES)}
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("group", choices=("natural","event"))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--deep",choices=(*D.DEEP,"d4_empty_long","d8_native"))
    args = parser.parse_args(ARGS)
    torch.set_num_threads(2)
    model,cfg,teacher = D.B.load()
    if args.deep:
        NAMES=tuple(dict.fromkeys(("chooser","joint_a","d4_empty","d4_empty_long",args.deep,"d8_native")))
    heads = {name:D.T.scorer() if name=="d8_native" else D.load_head(name) for name in NAMES[2:]}
    z = collect(model,cfg,teacher,heads,args.group,args.smoke)
    if not args.smoke:
        suffix=f"_{args.deep}" if args.deep else ""
        np.savez(D.OUT/f"{args.group}{suffix}.npz",**z)
        (D.OUT/f"{args.group}{suffix}.json").write_text(json.dumps(report(z),indent=2)+"\n")
