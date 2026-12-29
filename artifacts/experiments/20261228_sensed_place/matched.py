"""Train the larger placement reader without a measured point or map.
All input assembly on the training branch is separate from held-out scoring.
"""

from copy import deepcopy
import json
import sys
import time
import math
import os
import torch
import numpy as np
from combined import D, C, panel, INDEX, N, pinned, records, eligible, drift, O
from teach import load, getrows
from grade import read
import cue
import precision

clock = D.HOME.parent / "20261228_maze_clock"
sys.path.insert(0, str(clock))
from place_ref import choice, calc  # noqa: E402
from before import prior  # noqa: E402
import quiet  # noqa: E402

SEED = 722
NAMES = ("reliable", "drifting", "nearby")
FIXTURE = ("estimated-0", "estimated-2", "clean-2", "estimated-2-wrong")
BATCH, ROWS, CELLS = 8, 2048, 12
LIMIT = 1000
OUT = D.OUT


def stage(dev):
    if dev == "cuda":
        quiet.start()
        assert os.environ.get("CUDA_VISIBLE_DEVICES") == "0"
        torch.cuda.set_per_process_memory_fraction(0.82)
    C.DEV = dev


def crop_reference():
    # Constrain both evidence and the origin of the synthetic displacement to
    # the previous 64 steps. The actual query stays at the same time and
    # the same perturbation stream is used. No change to the geometry.
    from types import ModuleType

    new = ModuleType("near_motion")
    new.__file__ = C.__file__
    source = pinned.decode()
    edits = [
        (
            "torch.exp(torch.rand(B, device=dev) * s.log()).long()",
            "torch.exp(torch.rand(B, device=dev) * math.log(OLD)).long()",
        ),
        (
            "(torch.rand(B, rows, device=dev) * s[:, None]).long()",
            "s[:, None] - OLD + (torch.rand(B, rows, device=dev) * OLD).long()",
        ),
        ("(s * 81 / rows).log()", "torch.full((B,),math.log(OLD*81/rows),device=dev)"),
    ]
    for k, v in edits:
        assert source.count(k) == 1, k
        source = source.replace(k, v)
    exec(compile(source, "<motion in the previous 64>", "exec"), new.__dict__)
    new.DEV = C.DEV
    return new.practise


def inputs(name, device):
    assert name in (*NAMES, "cue", "variance")
    shards = list(D.SPLIT["fit"])
    # Same color code as in TEACH. Only RGB, a previously learned optical
    # estimate and the motion tape are needed. No absolute geometry file.
    data, spread = load(shards, "inferred")
    if name in ("cue", "variance"):
        data["cue"] = cue.commands(shards)
    if name in ("reliable", "cue", "variance"):
        data["pose"] = O.integrate(torch.cat([read(i, "instrument") for i in shards]).double())
    assert torch.count_nonzero(data["pose"][:, 0]) == 0
    return {k: v.to(device) for k, v in data.items()}, spread


def objective(model, z, fore=True):
    out = calc(model, z)

    def delta(q):
        x, v, y, p, g = q
        if fore:
            y, p = prior(
                model,
                torch.cat([z["x0"][:, None], x[:, :-1]], 1),
                torch.cat([z["P0"][:, None], v[:, :-1]], 1),
                z["u"],
            )
        return (C.miss(x, v, z["true"]) + C.miss(y, p, z["true"])).mean()

    return torch.stack([delta(o) for o in out]).mean(), out


def check(mode, dev):
    stage(dev)
    data, spread = inputs("drifting", dev)
    toy = C.Where().to(dev)
    torch.manual_seed(50)
    checks = {}
    for key, proc in [("whole", C.practise), ("nearby", crop_reference())]:
        torch.manual_seed(195)
        summaries = []
        for how in ("reference", mode):
            torch.manual_seed(7788)
            toy.zero_grad(set_to_none=True)
            z = proc(data, toy, 4, ROWS if dev == "cuda" else 64, 12, "exact")
            with choice(how):
                loss, out = objective(toy, z)
                loss.backward()
            summaries.append(
                (
                    z["a"][..., 0].exp().max().item(),
                    z["true"],
                    z["u"],
                    loss.detach(),
                    out[-1][0].detach(),
                    torch.cat([p.grad.flatten().float() for p in toy.parameters() if p.grad is not None]),
                )
            )
            del out
        x, y = summaries
        assert x[0] == y[0] and (x[0] <= 64.01 if key == "nearby" else x[0] > 64)
        d = [float((a - b).norm() / a.norm().clamp(min=1.0e-10)) for a, b in zip(x[1:], y[1:])]
        assert d[0] == 0 and d[1] == 0 and max(d[2:4]) < 0.001 and d[-1] < 0.01, d
        checks[key] = dict(max_age=x[0], delta=d)
        print(key, x[0], d, flush=True)
    report(mode + "_" + dev + "_matched", checks)


def report(name, d):
    (D.HOME / (name + ".json")).write_text(
        json.dumps(d, indent=1, allow_nan=False, default=lambda v: v.item()) + "\n"
    )


def train(name, dev="cuda", engine="fast", n=LIMIT, alias=None):
    stage(dev)
    label = alias or name
    target = OUT / f"motion-{label}.pt"
    assert not target.exists()
    if dev == "cuda":
        assert (D.HOME / (engine + "_" + dev + "_matched.json")).exists()
    data, spread = inputs(name, dev)
    torch.manual_seed(SEED)
    model = (
        cue.model(data) if name == "cue" else precision.model(name, data) if name == "variance" else C.Where()
    ).to(dev)
    optim = torch.optim.AdamW(model.parameters(), 0.003, weight_decay=0.001)
    batch = crop_reference() if name == "nearby" else C.practise
    if name in ("cue", "variance"):
        batch = cue.sample()
    log = []
    start = time.monotonic()
    meta = dict(
        name=name,
        dev=dev,
        engine=engine,
        seed=SEED,
        batch=BATCH,
        rows=ROWS,
        cells=CELLS,
        history=log,
        iterations=n,
    )
    saved = {}
    path = target.with_suffix(".resume")
    index = 0
    if path.exists():
        current = torch.load(path, map_location="cpu", weights_only=False)
        index = int(current["i"])
        assert {k: v for k, v in meta.items() if k != "history"} == {
            k: v for k, v in current["meta"].items() if k != "history"
        }
        log.extend(current["meta"]["history"])
        model.load_state_dict(current["state"])
        optim.load_state_dict(current["opt"])
        torch.set_rng_state(current["rng"])
        if dev == "cuda":
            torch.cuda.set_rng_state(current["cuda"])
        saved = current["saved"]
        del current
    with choice(engine):
        for i in range(index, n):
            for group in optim.param_groups:
                group["lr"] = (
                    0.003 * min(1.0, (i + 1) / 100) * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * i / n)))
                )
            if name == "variance":
                model.end()
            z = batch(data, model, BATCH, ROWS, CELLS, "exact")
            if name == "variance":
                model.sense(z["u"], z.pop("cue"))
            elif name == "cue":
                model.hear.expectation = z.pop("cue")
            # 'exact' here disables any *additional* corruption of the recorded teacher.
            # It cannot turn an estimate into the true trajectory.
            optim.zero_grad(set_to_none=True)
            loss, out = objective(model, z)
            loss.backward()
            size = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optim.step()
            if i % 50 == 0 or i == n - 1:
                row = dict(
                    index=i + 1,
                    sec=time.monotonic() - start,
                    loss=loss.item(),
                    trust=out[-1][4].mean().item(),
                    norm=size.item(),
                )
                print(name, row, flush=True)
                log.append(row)
            if (i + 1) % 100 == 0:
                now = {k: v.cpu().detach().clone() for k, v in model.state_dict().items()}
                if i + 1 in (500, n):
                    saved[i + 1] = now
                torch.save(
                    dict(
                        meta=meta,
                        state=now,
                        opt=optim.state_dict(),
                        rng=torch.get_rng_state(),
                        cuda=torch.cuda.get_rng_state() if dev == "cuda" else None,
                        i=i + 1,
                        saved=saved,
                    ),
                    target.with_suffix(".partial"),
                )
                target.with_suffix(".partial").replace(path)
            del loss, out, z
    torch.save(
        dict(state=deepcopy(model.cpu().state_dict()), meta=meta, saved=saved, spread=spread),
        target.with_suffix(".partial"),
    )
    target.with_suffix(".partial").replace(target)
    report("motion-" + label, meta)
    return model


def trial_inputs(spread, dev):
    which = panel[INDEX]
    shards = sorted(np.unique(which[:, 0]).tolist())
    keys = [(shards.index(sh) * 24 + off) for sh, off in which]
    rgb = getrows(shards, "codes")[keys].float()
    moments = ((rgb - spread[0]) / spread[1]).half()
    depth = torch.from_numpy(
        np.concatenate([np.load(OUT / f"pred-noisy_2401_2400-{i}.npz")["distance"] for i in shards])[keys]
    )
    points = O.rays(9, "cpu").flatten(1).T * depth[..., None]
    return dict(look=moments.to(dev), rel=points.to(dev), solid=(depth < 25).to(dev))


@torch.no_grad()
def test(name, dev="cuda", engine="fast", alias=None, prefix=None, trials=None):
    stage(dev)
    srcname = "reliable" if name.startswith("q") else name
    srcname = alias or srcname
    endpoint = torch.load(OUT / f"motion-{srcname}.pt", map_location="cpu", weights_only=False)
    model = (
        cue.model()
        if name == "cue"
        else precision.model(name)
        if name.startswith("q") or name == "variance"
        else C.Where()
    )
    model.load_state_dict(endpoint["state"])
    model.to(dev).eval()
    data = trial_inputs(endpoint["spread"], dev)
    rows, ix, maze, t, s, cell, d = eligible()
    src = records()
    # Held-out movement supplied by the trial instrument only after training.
    healthy = C.steps(src["pose"]).float()
    poor = torch.tensor(
        np.stack(
            [
                drift.sensed(x.numpy(), drift.ROBOTS["poor"], np.random.default_rng([7, j + 101]))
                for j, x in enumerate(src["pose"])
            ]
        ),
        dtype=torch.float32,
    )
    start = time.monotonic()
    if name in ("cue", "variance"):
        forecast = cue.for_test(panel, INDEX).to(dev)
    listed = tuple(FIXTURE) + (
        ("estimated-2-foreign", "clean-2-foreign") if name in ("cue", "variance") else ()
    )
    prefix = prefix or ("matched-" + name)
    for key in listed if trials is None else trials:
        target = OUT / f"{prefix}-{key}.npz"
        if target.is_file():
            continue
        active = healthy if key.startswith("clean") else poor
        if key.startswith("middle"):
            active = (healthy + poor) * 0.5
        late = int(key.split("-")[1])
        state = torch.zeros((N, 1001, 3), dtype=torch.float64, device=dev)
        live = C.Lives(data, torch.arange(N, device=dev), state, active.to(dev))
        if name.startswith("q"):
            live.P *= model.amount
            live.var *= model.amount
            live.doubt *= model.amount
        live.path[:, 1:] = torch.nan
        online = state.clone()
        cov = torch.zeros((N, 1001, 3, 3), device=dev)
        old = np.zeros((len(s), 3), float)
        bad = data["look"].roll(1, dims=2) if "wrong" in key else None
        # The CPU draws match the transfer, in the same order at each timestamp.
        generator = torch.Generator().manual_seed(2)
        tap = []
        with choice(engine):
            while live.s < 1000:
                n = min(64, 1000 - live.s)
                j = (live.s < t[ix]) & (t[ix] <= live.s + n)
                if np.any(j):
                    assert s[j].max() <= live.s
                    old[j] = live.path[maze[ix[j]], s[j]].cpu().numpy()
                # Draw on the CPU in all arms to preserve the actual samples.
                rand = torch.rand
                randint = torch.randint
                from unittest.mock import patch

                def sample(fn):
                    def wrap(*a, **kw):
                        where = kw.pop("device")
                        return fn(*a, **kw).to(where)

                    return wrap

                with (
                    patch.object(torch, "rand", sample(rand)),
                    patch.object(torch, "randint", sample(randint)),
                ):
                    z = live.stretch(model, ROWS, CELLS, n, bad, True, generator)
                z.pop("true")
                if name in ("cue", "variance"):
                    expected = forecast[:, live.now]
                    if key.endswith("foreign"):
                        expected = expected.unflatten(0, (2, -1)).roll(1, dims=1).flatten(0, 1)
                    if name == "cue":
                        model.hear.expectation = expected
                    else:
                        model.sense(z["u"], expected)
                out, stateh = model(
                    z["x0"],
                    z["P0"],
                    z["u"],
                    (z["rel"], model.code(z["look"]), z["on"]),
                    (z["m"], model.code(z["mlook"]), z["a"], z["ok"], z["bulk"]),
                    live.judge,
                )
                done = out[-1]
                live.lived(done, stateh)
                online[:, live.now] = live.path[:, live.now]
                cov[:, live.now] = done[1]
                if late:

                    def shift(v):
                        return torch.cat([v[..., :2].double() + live.mid, v[..., 2:].double()], -1)

                    tap = (tap + [(shift(done[0]), done[1], shift(done[2]), done[3], z["u"], live.now)])[
                        -late:
                    ]
                    *args, ids = (torch.cat(v, 0 if k == 5 else 1) for k, v in enumerate(zip(*tap)))
                    mu, V = C.carried_back(*args)
                    ids = ids[:-1]
                    live.path[:, ids] = mu[:, :-1]
                    live.doubt[:, ids] = V[:, :-1].float()
                    live.var[:, ids] = ((V[:, :-1, 0, 0] + V[:, :-1, 1, 1]) / 2).float()
        assert torch.isfinite(online).all() and np.isfinite(old).all()
        with target.with_suffix(".partial").open("wb") as f:
            np.savez_compressed(
                f,
                online=online.cpu().numpy(),
                cov=cov.cpu().numpy(),
                old=old,
                relative=data["rel"][maze[ix], s, cell].cpu().numpy(),
                steps=active.numpy(),
                prior=active.numpy(),
                label="noisy",
            )
        target.with_suffix(".partial").replace(target)
        print(name, key, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    op = sys.argv[1]
    if op == "check":
        check(*sys.argv[2:])
    elif op == "fit":
        train(*sys.argv[2:])
        test(*sys.argv[2:])
    elif op == "sweep":
        for name in ("q0", "q1", "q2", "q3"):
            test(name)
    elif op == "test":
        test(*sys.argv[2:])
    else:
        raise ValueError(op)
