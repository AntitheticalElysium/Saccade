"""Swap each preceding sensory token for the corresponding real token at a branch's first divergent movement."""

import sys
import torch
from . import feedback
from .core import live


def intervene(saved, w, name, state, real, actions, u, target):
    px = state.p[:, 0].float()
    lighting = state.v[:, 0].float()
    x, v = real
    n, width = px.shape[:2]
    selector = torch.eye(width, device="cuda", dtype=torch.bool)

    # All substitutions are diagnostic forks. None enters a dreamed state.
    def test(p, l):
        k = p.shape[1]
        pred, q = live.draw(
            w.motion,
            p.flatten(0, 1),
            l.flatten(0, 1),
            actions.repeat_interleave(k),
            u.repeat_interleave(k),
            return_logp=True,
        )
        score = q.exp().view(n, k, -1)
        index = (w.motion.protos == target[:, None]).all(-1).long().argmax(1)
        return score.gather(-1, index[:, None, None].expand(-1, k, 1)).squeeze(-1), (
            pred.view(n, k, 2) == target[:, None]
        ).all(2)

    hybrids = torch.where(selector[None, :, :, None], x[:, None], px[:, None])
    a, b = test(hybrids, lighting[:, None].expand(-1, width, -1))
    q, r = test(torch.stack([px, x, px], 1), torch.stack([lighting, v, v], 1))

    def add(key, z):
        saved.setdefault(name + "_" + key, []).append(z.cpu().numpy())

    add("correct", a)
    add("hit", b)
    add("sources", q)
    add("source_hit", r)
    add("class", w.reader(px, lighting).argmax(-1))
    add("real_class", w.reader(x, v).argmax(-1))
    add("error", (px - x).square().mean(-1))


def main(seed):
    # Use the exact warmups and draws of the main test. Here every method drives its own trajectory.
    import inspect

    src = inspect.getsource(feedback.run)
    i = src.index("            for parent, learned in")
    src = (
        src[:i]
        + """            marker=old.seedof(panel,left,0,h,'motion')
            u=torch.rand(4,device='cuda',dtype=torch.float64,generator=torch.Generator(device='cuda').manual_seed(marker))
            saved.setdefault("ep",[]).append([e.key for e in games])
            saved.setdefault("h",[]).append(np.full(4,h+1))
            saved.setdefault("actual",[]).append(actual[:,0].cpu().numpy())
            for name,w in ws.items():
                parent="native" if name in ("native","learned") else "spatial"
                truth=tuple(a[:,h] for a in real[parent])
                branch=states[name]
                intervene(saved,w,name,branch,truth,cmd[:,0],u,actual[:,0])
                step=w.sampled_step(branch,cmd,marker)
                _,_,_,signals,_=w.generate(branch,c,t,step,old.seedof(panel,left,0,h,"dream"),diagnostics=False)
                for field,z in [("step",step),("fix",signals[0]),("ended",signals[2])]:
                    saved.setdefault(name+"_"+field,[]).append(z[:,0].cpu().numpy())
        print(seed,'cell probe',left+4,round(time.monotonic()-start),flush=True)
    z={k:np.concatenate(v) for k,v in saved.items()}
    np.savez_compressed(OUT/f"cell_{seed}.npz",**z)
"""
    )
    env = dict(vars(feedback), intervene=intervene)
    exec(compile(src, "<endogenous cell substitutions>", "exec"), env)
    env["run"](seed)


if __name__ == "__main__":
    main(int(sys.argv[1]))
