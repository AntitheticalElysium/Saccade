"""The canonical memory (saccade/, 12-22) against Codex's one-pass implementation on the same trained weights and frames
(reference.py): the addresses and match scores, the store's rows, the four reads, the denoiser's outputs, the belief, and
the gradients of the denoiser and of every memory parameter. The chunks run in order through one store, as the trainer
runs them; the denoiser's own inputs are the recorded ones.
Run: MAMBA_DETERMINISTIC=1 PYTHONPATH=$PWD .venv/bin/python <this file> <reference.pt>
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

from saccade import model as M, train as T

DEV, P = torch.device("cuda"), 8


def rename(w):
    """His parameter names to the canonical ones; his key's inputs 26-27 were always zero and are gone."""
    out = {}
    for k, v in w.items():
        if k.startswith("visual."):
            k = "denoiser.place." + k[7:]
        elif k.startswith("assoc.n."):
            k = "belief.association.norm." + k[8:]
        elif k.startswith("assoc."):
            k = "belief.association." + k[6:]
        elif ".stores." in k and ".phi_v." in k:
            s = k.split(".")
            k = f"denoiser.place.phi_v.{s[3]}.{s[5]}"
        if k == "denoiser.place.key.0.weight" and v.shape[1] == 55:
            v = torch.cat([v[:, :26], v[:, 28:]], 1)
        out[k] = v
    return out


def rel(a, b):
    a, b = a.detach().float().cpu(), b.detach().float().cpu()
    return float((a - b).norm() / b.norm().clamp_min(1e-12))


def main(path):
    torch.backends.cuda.matmul.allow_tf32 = False
    T.pin_kernels()
    ref = torch.load(path, map_location="cpu", weights_only=False)
    cfg = T.load_cfg()
    cfg["data"]["streams"] = 2
    model = M.M0(cfg).to(DEV)
    T.set_location(model, cfg)
    w = rename(ref["weights"])
    missing = model.load_state_dict({k: v for k, v in w.items() if k in model.state_dict()}, strict=False).missing_keys
    assert all(k.startswith(("movement.", "denoiser.place.location.")) for k in missing), missing
    dropped = [k for k in w if k not in model.state_dict() and ".stores." not in k and k != "belief.association.age"]
    assert not dropped, dropped
    den, mem = model.denoiser, model.denoiser.place
    den.checkpoint = True
    loc, slots = mem.location, torch.as_tensor(np.asarray(ref["slots"])).long()
    out = {"offsets_equal": bool((loc.offset.cpu()[slots] - loc.offset.cpu()[slots[0]] == torch.as_tensor(ref["off"]) - torch.as_tensor(ref["off"])[0]).all())}
    store = mem.store(2, 12 * 64 + P, DEV, blank=P)
    assert torch.equal(store.slots.cpu(), slots)
    out["match_scores_max_error"] = float((mem.match(store.sim).cpu() - ref["sim"]).abs().max())
    carry, chunks = model.belief.initial(2, DEV), []
    for k, c in enumerate(ref["chunks"]):
        on = lambda v: v.to(DEV) if torch.is_tensor(v) else tuple(on(x) for x in v) if isinstance(v, (tuple, list)) else v
        chunk, args = {n: v.to(DEV) for n, v in c["chunk"].items()}, [on(a) for a in c["args"]]
        chunk["world"] = torch.zeros_like(chunk["episode"])                  # one world per lane
        percept = M.Percept(*(z.to(DEV).float()[:, P:] for z in c["percept"]), chunk["fixation"][:, P:])
        store.room(64, P)
        last = k == len(ref["chunks"]) - 1
        with torch.set_grad_enabled(last), T.autocast(DEV, cfg):
            run = mem.run(store, percept, chunk, P)
            run.scale = torch.cat([torch.ones(2, P), ref["db"]["quality"][:, k * 64:(k + 1) * 64].exp()], 1).to(DEV)   # shortcut_loss sets it
            y = den(*args[:7], run, pos=c["kwargs"]["pos"].to(DEV))
        store.t += 64
        x, seq, belief = (on(v) for v in c["belief"])
        with torch.no_grad(), T.autocast(DEV, cfg):
            b, carry = model.belief(x, carry, seq, fresh=torch.zeros_like(seq[:, ::2], dtype=torch.bool))
        theirs = {s: r[:, :, slots] for s, r in c["reads"].items()}
        chunks.append(dict(outputs=[rel(a, r) for a, r in zip(y, c["out"])], reads=[rel(run.reads[s], theirs[s]) for s in sorted(theirs)],
                           belief=rel(b, belief)))
        if last:
            g = torch.Generator(device=DEV).manual_seed(11)
            loss = sum((o.float() * torch.randn(o.shape, device=DEV, generator=g)).sum() for o in y)
            theirs = rename(ref["chunks"][-1]["grads"])
            named = {n: p for n, p in model.named_parameters() if n in theirs}
            assert named.keys() == theirs.keys(), theirs.keys() ^ named.keys()
            grads = dict(zip(named, torch.autograd.grad(loss, list(named.values()))))
            err = {n: (rel(grads[n], theirs[n]), float(theirs[n].norm())) for n in named}
            out["gradient_error"] = {"memory": {n: v for n, v in err.items() if ".place." in n},
                                     "denoiser_worst": sorted(((v[0], v[1], n) for n, v in err.items() if ".place." not in n), reverse=True)[:5],
                                     "all": float(sum((grads[n].cpu().float() - theirs[n].float()).square().sum() for n in named).sqrt()
                                                  / sum(theirs[n].float().square().sum() for n in named).sqrt())}
    at = slice(P, store.t)
    out["rows"] = dict(key=rel(store.key[:, at], ref["db"]["visual_key"]), value=rel(store.value[:, :, at].permute(1, 2, 3, 0, 4), ref["db"]["sensory"]),
                       quality=rel(store.quality[:, at], ref["db"]["quality"]))
    out.update(chunks=chunks, clock_error=mem.clock_error())
    Path(__file__).with_name("parity.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
