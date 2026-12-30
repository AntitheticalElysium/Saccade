"""No training examples chosen by answer. Validate timing, the unrolled system, controls and gradients."""

import sys, json, math, gc, tempfile
from pathlib import Path
from unittest.mock import patch
from base30 import M, TR, T, torch, np, RUN, HERE, C, sha, save, GPU, check
import phase30 as S
import develop30 as A
import curve29 as Q
import read29 as R
import stable


def literal(b, pairs, features, hold):
    assert not GPU
    now = list(hold[:-1])
    past = hold[-1]
    rows = []
    for j in range(features.size(1)):
        for phase, v in enumerate(
            (features[:, j], pairs[:, 2 * j], pairs[:, 2 * j + 1])
        ):
            x = v[:, None]
            for k in range(6):
                if phase == 1 and k in b.recollection.layers:
                    flag = b.recollection.layers.index(k)
                    blank = torch.zeros(x.shape[:2], dtype=torch.bool)
                    x = x + b.recollection.ask(
                        x, past.key, past.what, past.born, past.now, blank, flag
                    )
                y, now[k] = b.mixers[k](b.norms[k](x), now[k])
                x = x + y
            rows.append(b.final_norm(x))
        past = past.after(1)
    return torch.cat(rows, 1), (*now, past)


def same(a, b):
    return max(
        float((getattr(u, k) - getattr(v, k)).abs().max())
        for u, v in zip(a[:-1], b[:-1])
        for k in ("k", "v", "ssm", "angle")
    )


def serial(b, pairs, features, hold):
    x, car, y = S.phases(b, pairs, features, hold)
    return torch.stack((y, x[:, ::2], x[:, 1::2]), 2).flatten(1, 2), car


@torch.no_grad()
def timing(model):
    b = model.belief
    dev = C.DEV
    torch.manual_seed(692)
    n, l = 2, 11
    hold = b.initial(n, dev, 14)
    past = hold[-1]
    past.born.copy_(torch.arange(14, device=dev)[None])
    past.now.fill_(24)
    past.key.normal_(std=0.4)
    past.what.normal_()
    for block in b.recollection.read:
        block[-1].weight.normal_(std=0.022)
    pair = torch.randn(n, l * 2, 256, device=dev)
    aux = torch.randn(n, l, 256, device=dev)
    args = (b, pair, aux, hold)
    with TR.autocast(dev, model.cfg):
        y, ref = serial(*args)
        tick = 4

        def change(p, k):
            z = p.clone()
            z[:, k] += 3.15
            return z

        def proof(x, k):
            assert torch.equal(y[:, :k], x[:, :k])
            v = float((y[:, k] - x[:, k]).abs().max())
            assert v > 0.01
            return v

        a = proof(serial(b, change(pair, 2 * tick + 1), aux, hold)[0], 3 * tick + 2)
        p = proof(serial(b, change(pair, 2 * tick), aux, hold)[0], 3 * tick + 1)
        c = proof(serial(b, pair, change(aux, tick), hold)[0], 3 * tick)
        none = (*hold[:-1], b.recollection.nothing(n, dev, 14))
        no = serial(b, pair, aux, none)[0]
        assert torch.equal(y[:, :1], no[:, :1])
        assert float((y[:, 1] - no[:, 1]).norm()) > 1.0e-5
        assert torch.equal(ref[-1].now, past.now + l)
        output = dict(
            command=a,
            percept=p,
            proposal=c,
            clock=ref[-1].now,
            empty=float((y - no).norm()),
        )
        if not GPU:
            control, memory = literal(*args)
            error = float((control - y).abs().max())
            state = same(memory, ref)
            assert error < 0.001 and state < 0.001, (error, state)
            output.update(reference=error, carry=state)
    return output


def sample(name):
    _, arm, _ = A.settings("phases.json", name)
    e = A.Engine(arm)
    init = A.identity(e)
    d = C.block([(10, 7, "poor", 28439), (10, 1, "good", 28439)], total=128)
    with torch.no_grad():
        torch.manual_seed(915)
        e.head.express.weight.normal_(std=0.012)
        r = Q.without_drawing(
            e.net, e.head, arm, d, ("fresh", "now", "no_chunks", "no_moments")
        )
        # All placement estimates must use the intended phase even in every held-out causal control.
        for kind in ("full", "no_chunks", "fresh", "now", "no_moments"):
            x, risk = R.recovered(e.head, arm, d, r, kind)
            if kind == "full":
                assert torch.equal(x, r["field"])
                assert torch.equal(risk, r["prefix"])
            elif kind in ("fresh", "now", "no_chunks"):
                assert float((x - r["field"]).abs().max()) > 1.0e-5
        old = x.clone()
        e.head.express.weight.zero_()
    x = C.zeros(2, 128, e.net, C.DEV)
    torch.manual_seed(901)
    nxt, logs = e.forward(x, d, 0, 64, 0, np.array([False, False]))
    metrics = {k: float(v) for k, v in logs.items()}
    assert metrics["field"] == 0 and metrics["lrms"] > 0
    assert (
        e.head.express.weight.grad.norm() > 0 and e.head.listen.weight.grad.norm() > 0
    )

    def grab():
        return [float(x.core.in_proj.weight.grad.norm()) for x in e.net.belief.mixers]

    norms = grab()
    assert min(norms) > 0 and np.isfinite(norms).all()
    outcome = dict(
        initial=init,
        first=metrics,
        flow=norms,
        prior=T.digest((r["prior"].float(),)),
        prediction=T.digest((r["posterior"].float(),)),
        zero=not bool(r["field"][:, 0].count_nonzero()),
        peak=float(old.abs().max()),
    )
    assert outcome["zero"]
    return outcome


def check_inputs():
    S.valid()
    if GPU:
        TR.pin_kernels()
        torch.use_deterministic_algorithms(True)
    model, _, _ = S.D.world(C.DEV)
    test = timing(model)
    print("timing", test, flush=True)
    del model
    gc.collect()
    arms = {}
    with S.active(), stable.use():
        for k in (S.EARLIER, S.LATER):
            arms[k] = sample(k)
            print(k, arms[k]["flow"], flush=True)
            gc.collect()
    e, p = arms.values()
    assert e["initial"] == p["initial"] and e["first"] == p["first"]
    assert e["prior"] == p["prior"] and e["prediction"] != p["prediction"]
    expected = json.loads((HERE / "weight_math.json").read_text())["initial"]["present"]
    assert json.loads(json.dumps(e["initial"])) == expected
    return dict(checks=test, arms=arms)


def main():
    report = check_inputs()
    if GPU:
        # A real first group, including late history, reloaded into a new trainer.
        with (
            tempfile.TemporaryDirectory(dir=RUN) as tmp,
            patch.object(A, "RUN", Path(tmp)),
            S.active(),
        ):
            e, r = A.train("phases.json", S.EARLIER, 1)
            ident = A.identity(e)
            target = T.digest(e.head.parameters())
            path = Path(tmp) / ("phases-" + S.EARLIER) / "latest.pt"
            doc, arm, spec = A.settings("phases.json", S.EARLIER)
            sig = A.verify_spec(arm, spec)
            verify = A.Engine(arm)
            assert A.restore(path, sig, verify)[0] == 1
            assert A.identity(verify) == ident and target == T.digest(
                verify.head.parameters()
            )
            report.update(
                saved=ident, restored=True, peak=r[0]["peak"], cost=r[0]["seconds"]
            )
    save(
        "phase_gpu" if GPU else "phase_cpu",
        dict(
            code=sha(S.__file__),
            config=sha(HERE / "phases.json"),
            test=sha(__file__),
            report=report,
        ),
    )


if __name__ == "__main__":
    main()
