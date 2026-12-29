"""Make the order of every measurement explicit. Check causal indexing on one real camera window."""

import torch
from pathlib import Path
import json, sys, copy, gc, hashlib
import probe as P
from bridge import HOME, arm, current, maze
from resume import fingerprint


@torch.no_grad()
def streamed(fields, actor, result, info):
    seen, memories, keep = info

    def at(t):
        return maze.Seen(**current.each(vars(seen), lambda x: x[:, t : t + 1]))

    past, thoughts, actual = None, [], []
    for j in range(P.T):
        mem = tuple(q[j : j + 1] for q in memories)
        now = at(j)
        part = actor.think(fields, now, mem, past)
        end, past = actor.decide(fields, now, mem, part, past)
        thoughts.append(part[0])
        actual.append(end)
    diff = lambda a, b: float((a - b).abs().max())
    return dict(
        early=diff(torch.cat(thoughts, 1), result["early"]),
        decision=diff(torch.cat(actual, 1), result["action"]),
        cache=max(diff(x, y) for k in keep for x, y in zip(keep[k], past[k], strict=True)),
    )


def effect(a, b, sl):
    metrics = {}
    for k in a:
        if k == "sampled":
            continue
        z = torch.abs(a[k] - b[k])
        if k in ("key", "value"):
            z = z.unsqueeze(0)
        metrics[k] = float(z[:, sl].max())
    return metrics


def record(m, cfg, actor, st, raw, base, result, info, path):
    fields = m.denoiser.place.fields
    before = fingerprint(m.state_dict())
    Q = P.Q
    origin = Q + P.F
    baseline_late = P.inspect(m, cfg, actor, base, late=True)[0]
    scope = {}

    def measure(k, d):
        clip = P.footage(m, cfg, copy.deepcopy(st), d, 1)
        now = P.inspect(m, cfg, actor, clip)[0]
        r = scope[k] = dict(
            earlier=effect(result, now, slice(None, Q)),
            at=effect(result, now, Q),
            future=effect(result, now, slice(Q + 1, None)),
        )
        if k == "future":
            ready = P.inspect(m, cfg, actor, clip, late=True)[0]
            r["unsafe"] = effect(baseline_late, ready, slice(None, Q))
            # Change only the version of the physical addresses. Same
            # observations, old sensory evidence, draws, labels, and beliefs.
            old = copy.copy(base[1])
            other = copy.copy(base[1])
            for name in ["point", "eye", "ahead", "camera_var"]:
                setattr(old, name, getattr(base[2], name))
                setattr(other, name, getattr(clip[2], name))
            delayed1 = P.inspect(m, cfg, actor, (base[0], old, None))[0]
            delayed2 = P.inspect(m, cfg, actor, (base[0], other, None))[0]
            r["coordinates_alone"] = effect(delayed1, delayed2, slice(None, Q))
        print(
            k,
            r["earlier"]["action"],
            r["at"]["early"],
            r["at"]["action"],
            r.get("unsafe", {}).get("action"),
            flush=True,
        )
        del clip, now
        gc.collect()

    diagnostics = streamed(fields, actor, result, info)
    print("streamed", diagnostics, flush=True)
    # Glimpse position is changed. Neither the original coarse picture
    # nor the previous belief is modified.
    d = copy.deepcopy(raw)
    d["fixation"][:, origin] = (d["fixation"][:, origin] + 2) % 7 + 1
    measure("alternative", d)
    # New instruction seen with the observation. This should affect the initial guess.
    d = copy.deepcopy(raw)
    d["felt"][:, origin, 3:] = 1.0 - d["felt"][:, origin, 3:]
    measure("instruction", d)
    # A different ending. Freeze the instrument, isolating the impact of
    # the future images on hindsight addresses.
    d = copy.deepcopy(raw)
    d["frames"][:, origin:, :, :, :3] = 255 - d["frames"][:, origin:, :, :, :3]
    d["fixation"][:, origin:] = (d["fixation"][:, origin:] + 2) % 7 + 1
    d["reward"][:, origin:] += 1.0
    d["action"][:, origin - 1 :] = (d["action"][:, origin - 1 :] + 1) % 6
    d["prev_action"][:, origin:] = (d["prev_action"][:, origin:] + 1) % 6
    measure("future", d)
    # Discarded extra sensor channels. There must be no path to either output.
    d = copy.deepcopy(raw)
    d["position"].fill(-418.0)
    d["frames"][..., 3] = 255 - d["frames"][..., 3]
    measure("privileged", d)
    # Later address information includes future facts. No access to these
    # quantities is necessary to see earlier fields.
    ws = fingerprint({k: getattr(base[1], k) for k in (*base[1].ROWS, "key", "kin", "value")})
    assert all(p.grad is None for p in m.parameters())
    actor.zero_grad(set_to_none=True)
    _ = P.inspect(m, cfg, actor, base, grad=True)
    check = torch.stack([layer.attn.qkv.weight.grad.norm() for layer in actor.layers])
    assert torch.isfinite(check).all() and check.min() > 0
    grad = dict(
        layers=check.tolist(),
        memory=float(actor.whole.weight.grad.norm()),
        asks=[float(l.question.wish.weight.grad.norm()) for l in actor.asks.values()],
    )
    assert grad["memory"] > 0 and min(grad["asks"]) > 0
    assert all(p.grad is None for p in m.parameters())
    assert fingerprint(m.state_dict()) == before
    assert fingerprint({k: getattr(base[1], k) for k in (*base[1].ROWS, "key", "kin", "value")}) == ws
    receipt = dict(
        name=str(path.relative_to(arm.ROOT)),
        model=hashlib.sha256(path.read_bytes()).hexdigest(),
        layer_source=hashlib.sha256(Path(current.__file__).read_bytes()).hexdigest(),
        memory_source=hashlib.sha256(Path(maze.__file__).read_bytes()).hexdigest(),
        steps=P.T,
        crop=P.Q,
        episode=int(raw["world"][0, origin]),
        result=P.show(result),
        streamed=diagnostics,
        interventions=scope,
        gradients=grad,
        world_unchanged=True,
    )
    key = "pilot" if path.name == "pilot.pt" else "checks"
    (HOME / (key + ".json")).write_text(json.dumps(receipt, indent=1, allow_nan=False) + "\n")
    assert max(diagnostics.values()) < 1e-4
    assert all(max(r["earlier"].values()) < 5.0e-5 for r in scope.values())
    assert max(scope["privileged"]["at"].values()) == max(scope["privileged"]["future"].values()) == 0
    assert scope["alternative"]["at"]["early"] < 1.0e-5 and scope["alternative"]["at"]["action"] > 1.0e-4
    assert scope["instruction"]["at"]["early"] > 1.0e-5
    assert scope["future"]["at"]["action"] > 1.0e-4
    print("passed", key, flush=True)


if __name__ == "__main__":
    assert sys.argv[1] in ("pilot", "checks")
    P.test(
        arm.W / "run/pilot.pt" if sys.argv[1] == "pilot" else arm.HERE / "run/large/pieces/latest.pt",
        evaluate=record,
    )
