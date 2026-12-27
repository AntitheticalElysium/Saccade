"""Private full gate and monitor timings. Keep episodes, picks, eight levels and reciprocal draws unchanged."""

import contextlib
import gc
import hashlib
import inspect  # noqa: F401
import sys
import tempfile
import time
from types import ModuleType
from unittest.mock import patch

from runtime import (
    M,
    D,
    TR,
    B,
    torch,
    np,
    X,
    FAST,
    install,
    optimized,
    configuration,
    check,
    save,
    OUT,
)
import card
import measurements as bench
from saccade import predictive_eye as PE
from saccade import gaze_rollout as GR  # noqa: F401


def batch_mon(lanes=4, windows=8):
    source = (X / "independent.py").read_text()
    changes = [
        ("from common import M, D, TR, torch, np", "from runtime import M, D, TR, torch, np"),
        ('cfg["memory"]["sensor"]', "None"),
        ('("reward", "terminated", "action")', '("reward", "terminated", "action","felt")'),
    ]
    for old, new in changes:
        assert source.count(old) == 1, old
        source = source.replace(old, new)
    mod = ModuleType("_camera_histories")
    sys.modules[mod.__name__] = mod
    exec(compile(source, "<camera histories>", "exec"), mod.__dict__)
    return mod.Histories(lanes, windows)


def empty(self, p, key, what, born, now, gone, k):
    # Only legal if the test has explicitly supplied a completely empty store.
    q = self.question[k]
    blank = p.new_zeros(*p.shape[:-1], self.read[k][0].in_features - p.shape[-1])
    return self.read[k](torch.cat([q.norm(p), blank], -1))


def common():
    text = (X / "release.py").read_text()
    text = text[text.index("class Common:") : text.index("def verify_logits")]
    old = '("reward", "terminated", "action")'
    assert text.count(old) == 1
    text = text.replace(old, '("reward", "terminated", "action","felt")')
    ns = dict(globals())
    exec(compile(text, "<camera common>", "exec"), ns)
    return ns["Common"], ns["Record"]


@contextlib.contextmanager
def evaluation(mon, gaze):
    with contextlib.ExitStack() as pool:
        if mon != "base":
            mm = bench.install_batch() if mon == "batch" else batch_mon(int(mon))
            pool.enter_context(patch.object(TR, "_read", mm))
            pool.enter_context(
                patch.object(M.PlaceStore, "rekey", bench.reference_rekeys(M.PlaceStore.rekey))
            )
        if gaze != "base":
            use = PE.qualify
            rec = common()[0]

            def short(model, eye, episodes):
                def refuse(*a, **kw):
                    raise AssertionError("Only an empty release memory can be specialized")

                mind = model.belief.recollection
                with (
                    patch.object(mind, "room", 1),
                    patch.object(M.Recollection, "past", refuse),
                    patch.object(M.Recollection, "ask", empty),
                ):
                    # Leave the training graph and its past capacity untouched.
                    # Warm-up and policy evaluation use their own capture buffers.
                    from copy import copy

                    private = copy(eye.rollout)
                    private.graph = None
                    for attr in ("_qs_uniform", "output", "buffers", "_qs_state"):
                        if attr in vars(private):
                            delattr(private, attr)
                    active = private if gaze == "zero" else rec(private)
                    with patch.object(eye, "rollout", active):
                        return use(model, eye, episodes)

            pool.enter_context(patch.object(PE, "qualify", short))
        yield


def run_monitor(net, cfg, episodes, mode, width=None):
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    before = []
    old = M.shortcut_loss

    def collect(*a, **kw):
        y = old(*a, **kw)
        before.append(y[:, -1].float().cpu())
        return y

    with evaluation(mode, "base"), patch.object(M, "shortcut_loss", collect):
        op = TR._read
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t = time.perf_counter()
        got = TR.monitor(net, cfg, episodes, n_windows=width)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t
        saved = (
            torch.cat(before).reshape(-1, cfg["shortcut"]["k_max"]).numpy()
            if mode == "base"
            else np.concatenate(op.windows)
            if hasattr(op, "windows")
            else None
        )
    return dict(
        mode=mode,
        seconds=elapsed,
        output=got,
        mem=torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0,
    ), saved


@torch.no_grad()
def run_eye(net, cfg, episodes, stage, prev, gaze):
    rec, report = common()
    with tempfile.TemporaryDirectory(dir="/tmp", prefix="mazetest") as folder:
        dev = torch.device("cuda")
        eye = PE.Controller(net, cfg, folder, dev, 1)
        eye.load_state(
            dict(
                stage,
                published=prev["candidate"],
                served_version=prev["version"],
                buffer=None,
                anchor=None,
                optimizer=eye.opt.state_dict(),
                log_bytes=0,
                trace_rows=0,
            )
        )
        recorded = []

        # Capture the actual live choices without changing the run state.
        def around(fn):
            def wrapper(self, *args, **kw):
                v = fn(self, *args, **kw)
                recorded.append(v[0].detach().clone())
                return v

            return wrapper

        with evaluation("base", "base"):
            mind = net.belief.recollection
            with contextlib.ExitStack() as stack:
                if gaze != "base":

                    def empty_only(*a, **kw):
                        raise RuntimeError("a release has a nonempty past")

                    stack.enter_context(patch.object(mind, "room", 1))
                    stack.enter_context(patch.object(M.Recollection, "past", empty_only))
                    stack.enter_context(patch.object(M.Recollection, "ask", empty))
                eye.rollout = report(rec(eye.rollout) if gaze == "reuse" else eye.rollout)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                now = time.perf_counter()
                prev_rng = torch.cuda.get_rng_state()
                result = PE.qualify(net, eye, episodes)
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - now
                assert torch.equal(prev_rng, torch.cuda.get_rng_state())
                choices = torch.stack(eye.rollout.receipt).cpu().numpy()
                bundle = dict(
                    mode=gaze,
                    seconds=elapsed,
                    results=result,
                    count=int(choices.size),
                    hash=hashlib.sha256(choices.tobytes()).hexdigest(),
                    mem=torch.cuda.max_memory_allocated() / 2**30,
                )
                return bundle, choices


def scalar_data(q):
    if isinstance(q, dict):
        for k in sorted(q):
            yield from scalar_data(q[k])
    elif isinstance(q, (list, tuple)):
        for i in q:
            yield from scalar_data(i)
    elif isinstance(q, (int, float, np.number)):
        yield float(q)


def main(where, kind, name, n, opts="reference", modes=""):
    use_cuda = where == "cuda"
    check()
    cfg = configuration()
    if use_cuda:
        torch.cuda.set_per_process_memory_fraction(0.865)
        TR.pin_kernels()
    else:
        sys.path.insert(0, str(X.parent / "20261228_sensed_place"))
        import reference

        assert reference.B is B
        cpu = reference.slow()
        cpu.__enter__()
        torch.set_num_threads(2)
    net = M.M0(cfg)
    torch.manual_seed(1)
    card.lend(net)
    net.to(where).eval().requires_grad_(False)
    net.belief.recollection.room = 1265
    if not use_cuda:
        net.denoiser.record_read.register_forward_pre_hook(lambda m, x: (x[0].float(),))
    split = D.load_split(cfg)["monitor"]
    eps = split[: int(n)] if int(n) > 0 else split
    cap = None
    if not use_cuda:
        from dataclasses import replace

        eps = [replace(e, T=20 + j) for j, e in enumerate(eps)]
        cap = 10
    if kind == "eye":

        def read(k):
            return torch.load(
                card.PILOT.with_name(f"ckpt_{k:02d}.pt"), map_location="cpu", mmap=True, weights_only=False
            )["fixation_controller"]

        state, prev = read(4), read(3)
    results = dict(episodes=len(eps), measure=kind, device=where, options=opts, rows=[])
    selected = modes.split(",") if modes else (["base", "reuse"] if kind == "eye" else ["base", "4"])
    with install(FAST) if use_cuda else contextlib.nullcontext(), torch.no_grad():
        for md in selected:
            gc.collect()
            if use_cuda:
                torch.cuda.empty_cache()
            with optimized("reference" if md == "base" else opts):
                if kind == "eye":
                    stats, rows = run_eye(net, cfg, eps, state, prev, md)
                else:
                    stats, rows = run_monitor(net, cfg, eps, md, cap)
            if md == "base":
                ref = stats
                actual = rows
            if selected[0] == "base" and md != "base":
                if kind == "eye":
                    stats["changed"] = int((actual != rows).sum())
                    stats["numeric_gap"] = float(
                        np.max(
                            np.abs(
                                np.array(list(scalar_data(ref["results"])))
                                - np.array(list(scalar_data(stats["results"])))
                            )
                        )
                    )
                elif rows is not None:
                    stats["diff"] = float(np.abs(actual - rows).max())
                    stats["corr"] = float(np.corrcoef(actual.ravel(), rows.ravel())[0, 1])
                    stats["level_gap"] = float(np.max(np.abs(rows.mean(0) / actual.mean(0) - 1)))
                    stats["relative"] = float(np.mean(rows) / np.mean(actual) - 1)
            if rows is not None:
                np.save(OUT / f"{name}-{md}.npy", rows)
            results["rows"].append(stats)
            print(
                md,
                stats["seconds"],
                stats["mem"],
                {k: v for k, v in stats.items() if k not in ("output", "results")},
                flush=True,
            )
            save(name, results)


if __name__ == "__main__":
    main(*sys.argv[1:])
