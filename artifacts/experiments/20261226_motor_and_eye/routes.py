"""Matched autonomous visits with the pilot sensory contract.

The simulator is the 24 December rendering fast path, which was checked
against the original environment. Historical decisions in this loop come
only from the agent. Even the requested ID (as opposed to its color)
is invisible to it. All teacher answers arrive after the choice.
"""

import argparse, contextlib, json, os, subprocess, sys, tempfile, time
from pathlib import Path
from multiprocessing.connection import Listener
from unittest.mock import patch
from context import M, TR, HERE, REVIEW, torch, np, frozen
from stream import Motor, CONFIG
from online import Agent
from measurements import reference_rekeys

SIM = HERE.parent / "20261224_maze_motor" / "sim.py"
EXE = Path.home() / ".cache/sims/memory-maze-venv/bin/python"
FOCAL = 32 / np.tan(np.radians(40))


@contextlib.contextmanager
def simulators(seeds, size, nproc):
    names = [f"{size}:{s}" for s in seeds]
    jobs = []
    links = []
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env.update(
        CUDA_VISIBLE_DEVICES="",
        OMP_NUM_THREADS="1",
        LP_NUM_THREADS="1",
        MALLOC_ARENA_MAX="2",
        MUJOCO_GL="egl",
        MUJOCO_EGL_DEVICE_ID="2",
        PYOPENGL_PLATFORM="egl",
    )
    with tempfile.TemporaryDirectory(dir="/tmp", prefix="saccademaze-") as tmp:
        addr = tmp + "/link"
        try:
            with Listener(addr, "AF_UNIX", backlog=nproc) as listener:
                listener._listener._socket.settimeout(100.0)
                for w in range(min(nproc, len(seeds))):
                    jobs.append(subprocess.Popen([str(EXE), str(SIM), addr, *names[w::nproc]], env=env))
                for _ in jobs:
                    links.append(listener.accept())

            def recv(line):
                if not line.poll(210):
                    raise TimeoutError("maze worker")
                return line.recv()

            groups = [recv(line) for line in links]
            ids = np.asarray([names.index(k) for group in groups for k in group])
            assert sorted(ids) == list(range(len(names)))
            order = np.argsort(ids)

            def get():
                x = [one for line in links for one in recv(line)]
                return [x[i] for i in order]

            def act(command):
                assert len(command) == len(names)
                at = 0
                for l, g in zip(links, groups, strict=True):
                    l.send([int(command[i]) for i in ids[at : at + len(g)]])
                    at += len(g)

            yield get(), get, act
            for l in links:
                l.send(None)
            for j in jobs:
                if j.wait(timeout=30) != 0:
                    raise RuntimeError("simulation failed")
        finally:
            for l in links:
                l.close()
            # Only processes started by this context are owned here.
            for j in jobs:
                if j.poll() is None:
                    j.terminate()
            for j in jobs:
                if j.poll() is None:
                    j.wait(timeout=15)


def incoming(rows, lookup, previous, device):
    image, depth, position, rotation, goal, paid, touched, advice = (np.stack(v) for v in zip(*rows))
    n = len(rows)
    pose = (position, rotation.reshape(n, 3, 3), depth.reshape(n, 81).astype(np.float64))
    pair = tuple(x[None] for x in pose) if previous is None else tuple(np.stack([y, x]) for x, y in zip(pose, previous))
    pos = np.stack([M.SP.camera(*(x[:, j] for x in pair), FOCAL, 32.0, 7)[-1] for j in range(n)])
    to = lambda x: torch.as_tensor(x, device=device)[:, None]
    known = np.stack([col[idx] for col, idx in zip(lookup, goal)])
    c = dict(
        position=to(pos),
        frames=to(image),
        reward=to(paid.astype(np.float32)),
        first=to(np.full(n, previous is None)),
        terminated=to(np.zeros(n, bool)),
        world=to(np.arange(1, n + 1)),
        episode=to(np.arange(1, n + 1)),
        felt=to(np.concatenate([pos[:, -3:], known], 1).astype(np.float32)),
    )
    # The following tuple is for external scoring only.
    return c, pose, (goal.astype(int), paid, touched, advice)


def motor(m, cfg, ck, run, tag, device):
    ff = m.denoiser.place.fields
    act = Motor(cfg, sum(ff.moments.values()), tag).to(device)
    if run == "pilot":
        assert tag == "parallel"
        state = ck["motor"]["motor"]
    else:
        q = torch.load(HERE / "run" / run / (tag + ".pt"), map_location="cpu", mmap=True, weights_only=False)
        assert q["kind"] == tag
        state = q["model"]
    act.load_state_dict(state)
    act.requires_grad_(False).eval()
    if device.type == "cpu":
        for a in act.asks.values():
            a.back.register_forward_pre_hook(lambda _, x: (x[0].float(),))
    return act


@torch.no_grad()
def session(m, cfg, ck, opts, run, kind, dev, seeds):
    t0 = time.monotonic()
    n = len(seeds)
    act = motor(m, cfg, ck, run, kind, dev)
    seed = int(seeds[0]) + int(opts.noise)
    core = Agent(m, cfg, act, n, opts.steps, dev, seed, entries=opts.samples or None)
    if opts.rolling:
        from rolling import Rolling

        core.rolling = Rolling(core.f, core.st)
    trace = []
    pose = None
    rng = np.random.default_rng(seed + 45)
    toss = rng.random((opts.steps, n))
    with simulators(seeds, opts.size, opts.workers) as (colors, get, send):
        first = time.monotonic()
        for t in range(opts.steps + 1):
            c, pose, (g, r, touch, advice) = incoming(get(), colors, pose, dev)
            if t:
                trace[-1]["reward"] = r
                trace[-1]["touched"] = touch
                trace[-1]["advice"] = advice[np.arange(n), trace[-1]["goal"]]
                trace[-1]["shift"] = np.linalg.norm(pose[0] - trace[-1]["xyz"], axis=1)
            if t == opts.steps:
                break
            current, logits, fix = core.step(
                c,
                verify=opts.verify and t in (0, 1, 8, 65),
                uniform=torch.as_tensor(toss[t], device=dev) if opts.sample else None,
            )
            p = torch.softmax(logits.float(), -1).cpu().numpy()
            assert np.isfinite(p).all()
            choice = current.tolist()
            send(choice)
            trace.append(dict(goal=g, xyz=pose[0], command=np.array(choice), prob=p, fix=fix.cpu().numpy()))
        stop = time.monotonic()
    out = {k: np.stack([z[k] for z in trace]) for k in trace[0]}
    assert core.st.t == 8 + opts.steps
    out.update(seeds=seeds, startup=first - t0, play=stop - first)
    print(
        run,
        kind,
        seeds[0],
        len(seeds),
        "build %.2f play %.2f" % (first - t0, stop - first),
        ("peak %.2f" % (torch.cuda.max_memory_allocated() / 2**30) if dev.type == "cuda" else "cpu"),
        flush=True,
    )
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--size", default=15, type=int)
    p.add_argument("--mazes", default=8, type=int)
    p.add_argument("--batch", default=8, type=int)
    p.add_argument("--workers", default=4, type=int)
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--first", type=int, default=37260001)
    p.add_argument("--noise", type=int, default=0)
    p.add_argument("--samples", type=int, default=8192)
    p.add_argument("--runs", nargs="+", default=["pilot"])
    p.add_argument("--arms", nargs="+", default=["parallel"], choices=CONFIG)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--rolling", action="store_true")
    p.add_argument("--sample", action="store_true")
    p.add_argument("--name", required=True)
    args = p.parse_args()
    assert args.mazes % args.batch == 0 and "/" not in args.name
    dev = torch.device(args.device)
    if dev.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.836)
        TR.pin_kernels()
    else:
        sys.path.insert(0, str(REVIEW))
        from maze_cpu import cpu
        import inspect

        env = vars(__import__("cpu")).copy()
        exec(
            inspect.getsource(cpu).replace(
                "(b + h)[:, :, None, :] - torch.diag_embed(h)", "b[:, :, None, :] + (h[:, :, None, :] - torch.diag_embed(h))"
            ),
            env,
        )
        M.FunctionalMamba3.forward = env["cpu"]
    torch.manual_seed(5000)
    m, cfg, ck = frozen(dev)
    folder = HERE / "run" / args.name
    folder.mkdir(exist_ok=True)
    info = folder / "options.json"
    if info.exists():
        assert json.loads(info.read_text()) == vars(args)
    else:
        info.write_text(json.dumps(vars(args), indent=2))
    with (
        patch.object(M.PlaceStore, "rekey", reference_rekeys(M.PlaceStore.rekey)),
        torch.autocast("cuda", torch.bfloat16, enabled=dev.type == "cuda"),
    ):
        for a in range(0, args.mazes, args.batch):
            seeds = np.arange(args.first + a, args.first + a + args.batch)
            for run in args.runs:
                for kind in args.arms:
                    name = folder / f"{run}_{kind}_{a}.npz"
                    if name.exists():
                        continue
                    y = session(m, cfg, ck, args, run, kind, dev, seeds)
                    with name.with_suffix(".part").open("wb") as z:
                        np.savez_compressed(z, **y)
                    name.with_suffix(".part").replace(name)


if __name__ == "__main__":
    main()
