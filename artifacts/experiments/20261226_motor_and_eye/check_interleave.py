"""Causal single-step policies on the same real observation and command tape."""

import json, sys, time
from context import torch, D, TR, HERE, REVIEW, np, frozen
from stream import Motor
from online import Agent
from interleave import Interleaved
from check_offers import cpu_replay
from measurements import reference_rekeys
from context import M
from unittest.mock import patch


@torch.no_grad()
def verify(dev):
    if dev.type == "cpu":
        cpu_replay()
    else:
        TR.pin_kernels()
    torch.manual_seed(32)
    m, cfg, ck = frozen(dev)
    f = m.denoiser.place.fields
    mo = Motor(cfg, sum(f.moments.values()), "parallel").to(dev)
    mo.load_state_dict(ck["motor"]["motor"])
    mo.eval().requires_grad_(False)
    cpu = dev.type == "cpu"
    if cpu:
        for q in mo.asks.values():
            q.back.register_forward_pre_hook(lambda mod, args: (args[0].float(),))
    z = np.load(REVIEW / "maze_metadata.npz")
    eps = [D.Episode("artifacts/maze_v2", int(i), int(j), 1000, f"maze-v2:{i}:{j}") for i, j in zip(z["g"][:4], z["j"][:4])]
    n = 1 if cpu else 4
    length = 71 if cpu else 135
    draws = 384 if cpu else 8192
    raw = TR.tensors(D.gather(eps, [[(i, i + 1, t, 2, 2) for t in range(length)] for i in range(n)], None), dev)
    stats = {}
    with (
        torch.autocast("cuda", torch.bfloat16, enabled=not cpu),
        patch.object(M.PlaceStore, "rekey", reference_rekeys(M.PlaceStore.rekey)),
    ):
        for tag in ("split", "carry", "parallel"):
            mo.kind = tag
            T = length if tag == "split" or not cpu else 10
            arms = [Agent(m, cfg, mo, n, T, dev, 301, entries=draws), Interleaved(m, cfg, mo, n, T, dev, 301, entries=draws)]
            history = []
            for arm in arms:
                phase = []
                plans = []
                t0 = time.perf_counter()

                def choose(prior, fields, *coarse):
                    assert "frames" not in fields and "action" not in fields
                    plans.append(prior[:, 0].detach())
                    # External common fixation, no advantage to either implementation.
                    return arm.fixations[arm.clock]

                for i in range(T):
                    c = {k: x[:, i : i + 1] for k, x in raw.items() if k not in ("action", "prev_action", "fixation", "ts")}
                    _, logits, _ = arm.step(c, selector=choose, forced=raw["action"][:, i : i + 1])
                    phase.append(logits)
                assert len(plans) == T
                if not cpu:
                    torch.cuda.synchronize()
                history.append([torch.stack(phase), torch.stack(plans), time.perf_counter() - t0])
            a, b = arms
            x, y = history
            out = {}
            for i, k in enumerate(["logits", "plan"]):
                diff = (x[i] - y[i]).abs()
                out[k] = [float(diff.max()), float(diff.square().mean().sqrt()), float((diff.norm() / x[i].norm()))]
            out["changed"] = int((x[0].argmax(-1) != y[0].argmax(-1)).sum())
            out["count"] = n * T
            out["seconds"] = [x[2], y[2]]
            for name in ["codes", "world", "at", "look", "sharp", "there", "quality", "value", "point", "eye", "ahead"]:
                va, vb = (getattr(q.st, name) for q in arms)
                if name != "value":
                    torch.testing.assert_close(va, vb, rtol=0, atol=0, equal_nan=True)
                else:
                    out["write"] = [
                        float((va.float() - vb.float()).abs().max()),
                        float((va.float() - vb.float()).norm() / va.float().norm()),
                    ]
            assert torch.equal(a.pred, b.pred)
            out["cache"] = []
            for aa, bb in zip(a.cache["kv"], b.cache["kv"]):
                assert torch.equal(aa[-1], bb[-1])
                out["cache"].append([float((u.float() - v.float()).norm() / u.float().norm()) for u, v in zip(aa[:-1], bb[:-1])])
            print(tag, out, flush=True)
            assert out["logits"][2] < (0.02 if not cpu else 0.001)
            assert out["write"][1] < (0.02 if not cpu else 0.001)
            stats[tag] = out
    (HERE / f"interleave_{dev.type}.json").write_text(json.dumps(stats, indent=1) + "\n")


if __name__ == "__main__":
    verify(torch.device("cpu" if sys.argv[1] == "cpu" else "cuda"))
