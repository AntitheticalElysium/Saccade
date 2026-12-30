"""Release the visual graph with zero incoming gradient and preserve the actual optimization path."""

from contextlib import contextmanager, nullcontext
from unittest.mock import patch
import gc, json, sys
from base30 import C, D, T, TR, GPU, torch, np, HERE, OLD, RUN, save, sha
import develop30 as A
import interface30 as I
import stable


def select(e, x):
    assert e.arm.interface in I.MOTION_ONLY
    return x.detach() + x * 0.0


def clear_unused(e):
    # These predictions receive no gradient at all when the ordinary output is detached.
    for name, v in e.net.belief.memory_out.named_parameters():
        if v.grad is not None:
            torch._assert_async(
                (v.grad == 0).all(),
                "movement-only gradient reached a private decoder projection",
            )
        v.grad = None


step = A.Engine.step
counter = 0


def run_step(e):
    global counter
    clear_unused(e)
    result = step(e)
    counter += 1
    if counter <= 5 or counter % 300 == 0:
        print(
            "step",
            counter,
            "MB",
            round(torch.cuda.memory_allocated() / 1.0e6),
            flush=True,
        )
    return result


@contextmanager
def apply():
    with (
        patch.dict(I.objective.__globals__, select=select),
        patch.object(A.Engine, "step", run_step),
    ):
        yield


def grad_values(engine):
    return {
        f"{path}.{k}": None if v.grad is None else v.grad.detach().cpu().clone()
        for path, model in (("core", engine.net.belief), ("head", engine.head))
        for k, v in model.named_parameters()
    }


def optimizer(e):
    return T.digest(
        v for s in e.opt.state.values() for v in s.values() if torch.is_tensor(v)
    )


def run_test(arm, changed):
    _, settings, _ = A.settings("bridge.json", arm)
    e = A.Engine(settings)
    series = T.ordering(json.loads((HERE / "bridge.json").read_text())["spec"])
    data = C.block(series[0][:2], total=256)
    ctx = C.zeros(2, 256, e.net, C.DEV)
    rows = []
    for n in range(4):
        g = np.random.default_rng([61093, n, 7816])
        torch.manual_seed(int(g.integers(2**31 - 1)))
        boot = g.permutation(6)[:2] < 2
        with apply() if changed else nullcontext():
            ctx, terms = e.forward(ctx, data, n * 64, 64, n, boot, divisor=3)
            if changed:
                clear_unused(e)
            values = grad_values(e)
            e.step()
        states = {k: T.digest([a]) for k, a in terms.items()}
        moments = optimizer(e)
        rows.append((states, values, A.identity(e), moments))
        print(
            arm,
            changed,
            n,
            round(torch.cuda.memory_allocated() / 1.0e6),
            moments[:10],
            flush=True,
        )
    return rows


def test():
    comparisons = {}
    TR.pin_kernels()
    torch.use_deterministic_algorithms(True)
    with stable.use():
        for arm in I.MOTION_ONLY:
            first = run_test(arm, False)
            gc.collect()
            torch.cuda.empty_cache()
            second = run_test(arm, True)
            audit = []
            for a, b in zip(first, second):
                assert a[0] == b[0]
                none = [k for k, d in a[1].items() if d is None]
                missing = [
                    k for k, d in a[1].items() if (d is None) != (b[1][k] is None)
                ]
                assert not missing, (none, missing)
                errors = [
                    (k, (d - b[1][k]).abs().max().item())
                    for k, d in a[1].items()
                    if d is not None and not torch.equal(d, b[1][k])
                ]
                assert not errors, errors[:10]
                assert a[2] == b[2] and a[3] == b[3]
                audit.append(
                    dict(
                        terms=len(a[0]),
                        params=len(a[1]),
                        none=none,
                        digest=a[3],
                        exact=True,
                    )
                )
            comparisons[arm] = audit
            del first, second
            gc.collect()
            torch.cuda.empty_cache()
    save(
        "no_visual_gradients",
        dict(results=comparisons, program=sha(__file__), interface=sha(I.__file__)),
    )


if __name__ == "__main__":
    assert GPU
    if sys.argv[1] == "test":
        test()
    else:
        arm = sys.argv[1]
        assert arm in I.MOTION_ONLY
        proof = json.loads((HERE / "no_visual_gradients.json").read_text())
        assert proof["program"] == sha(__file__) and proof["interface"] == sha(
            I.__file__
        )
        with apply():
            A.train("bridge.json", arm)
        save(
            "branch_" + arm,
            dict(
                program=sha(__file__),
                proof=sha(HERE / "no_visual_gradients.json"),
                updates=counter,
                checkpoint=sha(RUN / ("bridge-" + arm) / "latest.pt"),
            ),
        )
