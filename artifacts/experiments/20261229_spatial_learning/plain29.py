"""Two additional reference continuations with plain spatial reads and no new sensory inputs to the neural core."""

from contextlib import nullcontext
from pathlib import Path
import json, sys
from unittest.mock import patch
from base29 import HERE, TR, torch, np, GPU, sha, save
import core29 as C
import training29 as T
import evaluate29 as E

recorded = C.block
Agent = C.Engine


def intact(rows, *args, **kwargs):
    return recorded([(g, j, "clean", seed) for g, j, m, seed in rows], *args, **kwargs)


def spec():
    doc = json.loads((HERE / "study.json").read_text())
    doc["label"] = "control"
    doc["spec"]["control"] = dict(
        code=sha(__file__), drift="original sensor mix", calm="repeat the clean recording"
    )
    doc["base"].update(visual=False, teach=False, lr=0.0, mode="local")
    doc["arms"] = {"drift": {}, "calm": {}}
    doc["evaluation"]["modes"] = {"main": ["file", "off", "earlier"]}
    return doc


class Plain(Agent):
    def __init__(self, arm):
        assert not arm.teach and not arm.visual and arm.lr == 0.0
        super().__init__(arm)
        self.parent_head = T.digest(self.head.parameters())

    def forward(self, *args, **kwargs):
        # Vectors in the listener are identically zero. No attenuation by uncertainty.
        torch._assert_async((self.head.listen.weight == 0.0).all(), "unexpected message")
        return super().forward(*args, **dict(kwargs, intervention="file"))


def exact():
    if GPU:
        import stable

        TR.pin_kernels()
        torch.use_deterministic_algorithms(True)
    with stable.use() if GPU else nullcontext():
        arm = C.Arm("drift", **spec()["base"])
        agent = Plain(arm)
        w = agent.net
        length = 32 if GPU else 16
        tape = [(10, 0, "poor", 28439), (10, 1, "good", 28439)]
        data = recorded(tape, total=2 * length)
        true = intact(tape, total=2 * length)
        assert torch.equal(data[2], true[2])
        assert not torch.equal(data[1]["pose"], true[1]["pose"])
        assert torch.equal(true[1]["step"], C.SP.motion(true[0]["position"][:, C.P :]))
        p = C.zeros(2, 2 * length, w, C.DEV)
        q = C.zeros(2, 2 * length, w, C.DEV)
        case = np.array([True, False])
        rows = []
        for n in range(2):
            j = n * length
            torch.manual_seed(1345 + n)
            c = C.section(data[0], j, j + length + C.P)
            mem, hold, cache, rec, s = q
            C.settle(w, c, mem, cache)
            original, after, cached, r = TR.p1_losses(
                w, c, hold, cache, agent.cfg, case, 15625 + n, rec, mem
            )
            main = w.harmoniser(TR.groups(original))
            grads = torch.autograd.grad(main, tuple(w.belief.parameters()), allow_unused=True)
            mem.t += length
            q = (mem, C.detached(after, hold[-1]), cached.detach(), r.detach(), s)
            torch.manual_seed(1345 + n)
            p, terms = agent.forward(p, data, j, length, n, case)
            gap = max(float((v.detach() - terms[k]).abs()) for k, v in original.items())
            prior = float((p[2] - cached.detach()).abs().max())
            allg = [(v, h.grad) for v, h in zip(grads, w.belief.parameters()) if v is not None]
            assert all(b is not None for a, b in allg)
            # Accumulate dot products and norms over the full core in double precision.
            before = torch.cat([a.flatten().double() for a, b in allg])
            new = torch.cat([b.flatten().double() for a, b in allg])
            relative = float((before - new).norm() / before.norm())
            cosine = float(torch.nn.functional.cosine_similarity(before, new, dim=0))
            assert prior < 0.0001 and gap < 0.0005 and relative < 0.02 and cosine > 0.999, (
                prior,
                gap,
                relative,
                cosine,
            )
            rows.append(dict(step=n, prior=prior, loss=gap, relative=relative, cosine=cosine))
            print(n, rows[-1], flush=True)
            agent.step()
            assert agent.parent_head == T.digest(agent.head.parameters())
            del original, grads, allg, main
        save("control_check_" + C.DEV.type, dict(code=sha(__file__), verified=True, steps=rows))


def train(name):
    cfg = spec()
    assert name in cfg["arms"] and cfg == json.loads((HERE / "control.json").read_text())
    proof = json.loads((HERE / "control_check_cuda.json").read_text())
    assert proof["code"] == sha(__file__) and proof["verified"]
    with (
        patch.object(C, "Engine", Plain),
        patch.object(C, "block", intact if name == "calm" else recorded),
    ):
        engine, _ = T.run(C.Arm(name, **cfg["base"]), cfg["spec"], cfg["label"], keep=cfg["keep"])
    assert T.digest(engine.head.parameters()) == engine.parent_head


if __name__ == "__main__":
    if sys.argv[1] == "test":
        save("control", spec())
        exact()
    elif sys.argv[1] == "score":
        cfg = spec()
        assert cfg == json.loads((HERE / "control.json").read_text())
        for m in sys.argv[3].split(","):
            E.work(
                "control.json",
                sys.argv[2],
                m,
                cfg["evaluation"]["modes"]["main"],
                batch=2,
                reps=4,
                forced="file",
            )
    else:
        train(sys.argv[1])
