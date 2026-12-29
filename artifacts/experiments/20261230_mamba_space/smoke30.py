"""Check maturation controls, gradients on each trainable component and group-boundary restart."""

import gc, time, json, tempfile
from pathlib import Path
from unittest.mock import patch
from base30 import D, C, M, T, TR, HERE, RUN, OLD, sha, torch, np, GPU, save, check
import develop30 as A


def initial():
    arms = {}
    for name in ("warm", "reset", "large", "young", "youngjoint"):
        check()
        doc, arm, spec = A.settings("small.json", name)
        eng = A.Engine(arm)
        prev = A.identity(eng)
        assert not eng.opt.state
        st = eng.net.belief.initial(1, C.DEV)
        elements = sum(t.ssm.numel() for t in st[:-1])
        assert elements == 6 * 256 * arm.cells
        assert (
            not eng.head.express.weight.count_nonzero()
            and not eng.head.change[-1].weight[:2].count_nonzero()
        )
        assert not eng.head.listen.weight.count_nonzero()
        shared = prev
        arms[name] = dict(initial=shared, cells=elements)
        del eng, st
        gc.collect()
    assert len(set(v["initial"]["head"][1] for v in arms.values())) == 1
    for m in ("reset", "young", "youngjoint"):
        assert arms[m]["initial"]["mamba"] == arms["reset"]["initial"]["mamba"]
    for m in ("reset", "large"):
        for p in ("sensor", "world"):
            assert arms[m]["initial"][p] == arms["warm"]["initial"][p]
    assert all(
        arms["young"]["initial"][k] == arms["youngjoint"]["initial"][k]
        for k in ("world", "sensor", "head")
    )
    assert all(
        arms["young"]["initial"][k][1] != arms["warm"]["initial"][k][1]
        for k in ("world", "sensor", "mamba")
    )
    return arms


def test(which):
    # One full two-group run followed by a literal disk restore from the preceding group.
    check()
    with tempfile.TemporaryDirectory(dir=RUN) as tmp, patch.object(A, "RUN", Path(tmp)):
        engine, trace = A.train("small.json", which)
        final = A.identity(engine)
        first_tag = trace[0]["first"]
        last_tag = trace[-1]["last"]
        assert first_tag["field"] == 0 and last_tag["field"] > 0
        checknet = T.digest(engine.net.state_dict().values())
        probe = T.brief(engine)
        del engine
        gc.collect()
        name = Path(tmp) / ("smoke30-" + which)
        (name / "end-1.pt").replace(name / "latest.pt")
        resumed, second = A.train("small.json", which)
        matched = checknet == T.digest(resumed.net.state_dict().values()) and probe == T.brief(resumed)
        gap = max(abs(last_tag[k] - second[-1]["last"][k]) for k in last_tag)
        assert matched and gap == 0.0, (matched, gap)
        del resumed
        gc.collect()
        return dict(end=final, start=first_tag, terminal=last_tag, exact=matched, gap=gap)


def check_gradient():
    import stable

    _, arm, _ = A.settings("small.json", "young")
    eng = A.Engine(arm)
    data = C.block([(10, 0, "good", 28439), (10, 3, "poor", 28439)], total=96)
    ctx = C.zeros(2, 96, eng.net, C.DEV)
    groups = dict(
        belief="belief.mixers.",
        encoder="perception.",
        outcome="outcome.",
        denoiser="denoiser.",
        memory="denoiser.place.",
        read="belief.recollection.",
        movement="movement.",
        range="distance.",
    )
    with stable.use():
        for i in range(3):
            torch.manual_seed(42 + i)
            ctx, log = eng.forward(ctx, data, i * 32, 32, i, np.array([False, True]))
            if i == 2:

                def strength(part):
                    return float(
                        torch.stack(
                            [
                                v.grad.float().norm()
                                for n, v in eng.net.named_parameters()
                                if n.startswith(part) and v.grad is not None
                            ]
                        ).norm()
                    )

                seen = {k: strength(p) for k, p in groups.items()}
                seen["listener"] = float(eng.head.listen.weight.grad.norm())
                seen["expression"] = float(eng.head.express.weight.grad.norm())
                seen["scale"] = float(eng.head.mass[-1].weight.grad.norm())
                assert min(seen.values()) > 0 and np.isfinite(list(seen.values())).all(), seen
            eng.step()
    return seen


if __name__ == "__main__":
    assert GPU
    TR.pin_kernels()
    cases = initial()
    gradients = check_gradient()
    print("live gradients", gradients, flush=True)
    for name in ("reset", "young", "youngjoint", "large"):
        cases[name].update(test(name))
    assert all(
        cases["young"]["start"][key] == cases["youngjoint"]["start"][key]
        for key in ("g1", "reward", "reward_forecast", "space", "field", "scale")
    )
    save("preflight", dict(arms=cases, gradients=gradients, files=A.sources(), script=sha(__file__)))
    print("all initializations checked", flush=True)
