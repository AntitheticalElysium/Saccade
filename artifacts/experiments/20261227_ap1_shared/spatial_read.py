"""One saved world. Use the 25 December selection, reader and draw.
CPU reuses the literal reductions on the original and shared-memory paths.
An optional CUDA invocation runs only after the training device is released.
"""

import sys, time, gc, ast, inspect, textwrap
import numpy as np
from forecast import D as HERE, R, REVIEW, ROOT, setup


def install_reference(p):
    from light_reduce import reduce
    import torch.nn.functional as F

    M = p.M
    J = p.judge
    torch = p.torch
    oldpath = REVIEW / "reset_light.py"
    tree = ast.parse(oldpath.read_text())
    tree.body = [
        x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name in ("earlier", "shared", "addresses")
    ]
    env = {"M": M, "F": F, "torch": torch, "np": np, "reduce": reduce}
    exec(compile(tree, str(oldpath), "exec"), env)
    if p.NEW:
        M.AS.Recall.apply = staticmethod(env["shared"])
    else:
        M.FU.Sightings.apply = staticmethod(env["earlier"])
    src = textwrap.dedent(inspect.getsource(J.Reader.__init__))
    assert src.count("devices=[DEV]") == 1
    context = vars(J).copy()
    exec(src.replace("devices=[DEV]", "devices=[]"), context)
    J.Reader.__init__ = context["__init__"]
    return J


def context(dev, role, age):
    if dev == "cpu":
        p, _ = setup(role, age)
        J = install_reference(p)
        m, cfg = p.load()
        m.denoiser.record_read.register_forward_pre_hook(lambda _, x: (x[0].float(),))
        return p.torch, p.DATA, p.TRAIN, J, m, cfg
    root = {
        "old": ROOT,
        "pilot": HERE.parent / "20261225_grown_together" / "arm" / "craftax",
        "new": HERE / "arm" / "craftax",
    }[role]
    sys.path[:0] = [str(root), str(HERE.parent / "20261225_grown_together")]
    import torch, judge as J
    from saccade import train as TR, model as M, data as data

    TR.pin_kernels()
    who = {"old": "saccade_ap15", "new": "saccade_ap1_shared_craftax", "pilot": "saccade_asking_craftax"}[role]
    ck = torch.load(
        ROOT / "artifacts" / who / "p1_world1" / f"ckpt_{age:02d}.pt",
        map_location="cpu",
        mmap=True,
        weights_only=False,
    )
    m = M.M0(ck["cfg"]).eval().requires_grad_(False).cuda()
    m.load_state_dict(ck["model"])
    return torch, data, TR, J, m, ck["cfg"]


def measure(dev, role, age, ix=None):
    torch, data, TR, J, m, cfg = context(dev, role, age)
    split = data.load_split(cfg)
    panel = J.Panel(split)
    assert len(panel.worlds) == 144
    chosen = np.linspace(0, 143, 24, dtype=int)
    path = R / f"spatial_{dev}_{role}_{age}"
    path.mkdir(exist_ok=True)
    started = time.monotonic()
    torch.manual_seed(0)
    with torch.no_grad(), TR.autocast(J.DEV, cfg):
        reader = J.Reader(m, cfg, [e for e in split["monitor"] if e.world])
        print("refit", reader.error, round(time.monotonic() - started, 1), flush=True)
        for i in chosen if ix is None else chosen[:ix]:
            i = int(i)
            target = path / f"{i:03d}.npz"
            if target.exists():
                continue
            x = panel.worlds[i]
            times, kind = panel.frames(i)
            life, st = J.life(m, cfg, x, [0, x[0].shard, x[0].slot])
            print("history", i, len(times), round(time.monotonic() - started, 1), flush=True)
            rows = []
            for j, t in enumerate(times):
                t = int(t)
                z = J.draw(m, cfg, life, st, t)
                real, light = life["P"].p[0, t].float(), life["P"].v[0, t].float()
                truth = J.coarse(life["c"]["frames"][0, t])

                def err(v):
                    return (reader(v, light) - truth).square().mean(-1)

                obs = err(z[0])
                gone = err(z[1])
                a = np.stack(
                    [
                        np.full(81, i),
                        np.full(81, t),
                        kind[j],
                        obs.mean(0).cpu(),
                        gone.mean(0).cpu(),
                        obs[0].cpu(),
                        gone[0].cpu(),
                        err(real).cpu(),
                        (z[0] - real).square().mean((0, -1)).cpu(),
                        (z[1] - real).square().mean((0, -1)).cpu(),
                    ],
                    axis=1,
                )
                rows.append(a[kind[j] >= 0])
            a = np.concatenate(rows)
            assert np.isfinite(a).all()
            with target.with_suffix(".part").open("wb") as h:
                np.savez_compressed(h, rows=a, reader=reader.error)
            target.with_suffix(".part").replace(target)
            del life, st, z
            if dev == "cpu":
                data.shard.cache_clear()
            gc.collect()
            print("scored", i, len(a), round(time.monotonic() - started, 1), flush=True)
    if dev == "cpu":
        assert not torch.cuda.is_initialized()


if __name__ == "__main__":
    measure(sys.argv[1], sys.argv[2], int(sys.argv[3]), None if len(sys.argv) == 4 else int(sys.argv[4]))
