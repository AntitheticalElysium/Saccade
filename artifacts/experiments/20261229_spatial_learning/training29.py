"""Bounded continuations at matched exposure. Stop or restart only at a complete group of whole walks."""

from __future__ import annotations
import gc, json, os, time, sys, hashlib
from dataclasses import asdict
from pathlib import Path
from base29 import HERE, RUN, torch, GPU, TR, SHA, save, sha, M, CK
import numpy as np
import core29 as C
from core29 import Arm
from contextlib import nullcontext


def signature(arm, plan):
    keys = [
        "base29.py",
        "gpu.sh",
        "sharing29.py",
        "../20261228_camera_world/stable.py",
        "../20261228_camera_world/ordered.py",
        "core29.py",
        "coherence29.py",
        "observation29.py",
        "spatial29.py",
        "belief29.py",
        "frame29.py",
        "training29.py",
        "stats.json",
        "kernel29.py",
        "fast29.py",
        "build_recall.py",
        "../20261228_aw16_motor/live.py",
        "../20261228_aw16_motor/aw16.py",
        "../20261228_aw16_motor/processor.py",
        "../20261227_ap16_mazes/package.json",
    ]
    return dict(
        parent=SHA,
        arm=asdict(arm),
        plan=plan,
        torch=str(torch.__version__),
        device=C.DEV.type,
        code={k: sha(HERE / k) for k in keys},
    )


def ordering(spec):
    r = np.random.default_rng(spec["order"])
    conditions = spec["conditions"]
    allrows = [(g, j, m, 28439) for g in spec["shards"] for j in range(24) for m in conditions]
    assert all(10 <= g <= 19 for g in spec["shards"])
    chunks = []
    while len(chunks) < spec["groups"]:
        idx = r.permutation(len(allrows))
        split = spec["batch"]
        for v in range(0, len(idx) - split + 1, split):
            chunks.append([allrows[j] for j in idx[v : v + split]])
    return chunks[: spec["groups"]]


def store(path, sig, k, engine, lines):
    item = dict(
        signature=sig,
        completed=k,
        belief=engine.net.belief.state_dict(),
        head=engine.head.state_dict(),
        opt=engine.opt.state_dict(),
        trace=lines,
    )
    temp = path.with_suffix(".writing")
    torch.save(item, temp)
    temp.replace(path)


def recover(path, sig, engine):
    if not path.exists():
        return 0, []
    item = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    assert sig == item["signature"]
    engine.net.belief.load_state_dict(item["belief"])
    engine.head.load_state_dict(item["head"])
    engine.opt.load_state_dict(item["opt"])
    return item["completed"], item["trace"]


def digest(k):
    digest = hashlib.sha256()
    for y in k:
        digest.update(y.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def brief(engine):
    return dict(belief=digest(engine.net.belief.state_dict().values()), head=digest(engine.head.parameters()))


def run(arm, spec, label, limit=None, keep=()):
    if GPU:
        import stable

        assert Path(stable.__file__).parent == HERE.parent / "20261228_camera_world"
        torch.use_deterministic_algorithms(True)
        with stable.use():
            return fit(arm, spec, label, limit, keep)
    return fit(arm, spec, label, limit, keep)


def fit(arm, spec, label, limit=None, keep=()):
    assert spec["frames"] % spec["length"] == 0 and spec["frames"] <= 1000
    assert spec["batch"] % spec["micro"] == 0 and spec["batch"] >= 2
    name = label + "-" + arm.name
    path = RUN / name
    path.mkdir(exist_ok=True)
    sig = signature(arm, spec)
    if GPU:
        TR.pin_kernels()
    engine = C.Engine(arm)
    ckpt = path / "latest.pt"
    num, lines = recover(ckpt, sig, engine)
    cases = ordering(spec)
    manifest = path / "recipe.json"
    meta = dict(signature=sig, order=cases)
    if manifest.exists():
        assert json.loads(manifest.read_text()) == json.loads(json.dumps(meta))
    else:
        save("recipe", meta, path)
    print("start", name, "restored", num, "of", len(cases), brief(engine), flush=True)
    length, b, m = spec["length"], spec["batch"], spec["micro"]
    tic = time.monotonic()
    trace_time = tic
    for group in range(num, min(len(cases), len(cases) if limit is None else limit)):
        if GPU:
            torch.cuda.reset_peak_memory_stats()
        games = cases[group]
        chunks = []
        for a in range(0, b, m):
            data = C.block(games[a : a + m], total=spec["frames"])
            ctx = C.zeros(m, spec["frames"], engine.net, C.DEV)
            chunks.append([data, ctx])
        count = 0
        credits = []
        rows = []
        for j, start in enumerate(range(0, spec["frames"], length)):
            from sharing29 import check

            check()
            idx = group * spec["frames"] // length + j
            gen = np.random.default_rng([spec["order"], idx, 7816])
            torch.manual_seed(int(gen.integers(2**31 - 1)))
            boot = gen.permutation(b) < max(1, round(b * 0.25))
            sub = []
            lastblock = spec["frames"] // length - 1
            sampling = arm.teach and arm.visual and group % 6 == 0 and j in (1, lastblock // 2, lastblock)

            def tap(bridge, terms, obj):
                from coherence29 import probe

                credits.append(
                    dict(
                        at=start,
                        sensors=games[:m],
                        flow=probe(bridge, terms, obj, thin=spec.get("thin", False)),
                    )
                )

            for i, (data, ctx) in enumerate(chunks):
                carry, losses = engine.forward(
                    ctx,
                    data,
                    start,
                    length,
                    idx,
                    boot[i * m : (i + 1) * m],
                    divisor=len(chunks),
                    tap=tap if sampling and i == 0 and spec.get("measure", False) else None,
                )
                chunks[i][1] = carry
                sub.append(torch.stack([v.float() for v in losses.values()]))
            w, a = engine.step()
            rows.append(torch.cat([torch.stack(sub).mean(0), w[None], a[None]]))
            count += length * b
            del data, ctx, carry
        # No partial state can span groups. A resumed process reconstructs the next group from its seed.
        del chunks
        out = torch.stack(rows).cpu().numpy()
        keys = list(losses) + ["world_gradient", "head_gradient"]
        assert np.isfinite(out).all()
        if not group or group % 5 == 0:
            gc.collect()
        summary = dict(
            group=group + 1,
            updates=idx + 1,
            frames=(group + 1) * count,
            groupsize=count,
            credits=credits,
            loss=dict(zip(keys, out.mean(0).tolist())),
            first=dict(zip(keys, out[0].tolist())),
            last=dict(zip(keys, out[-1].tolist())),
            peak=int(torch.cuda.max_memory_allocated()) if GPU else 0,
            seconds=time.monotonic() - trace_time,
        )
        lines.append(summary)
        if group + 1 in keep:
            snapshot = path / f"end-{group + 1}.pt"
            store(snapshot, sig, group + 1, engine, lines)
        if (
            (group + 1) % spec.get("save_every", 5) == 0
            or group == 0
            or group + 1 == limit
            or group + 1 == len(cases)
            or group + 1 in keep
        ):
            assert signature(arm, spec) == sig
            store(ckpt, sig, group + 1, engine, lines)
        save("trace", lines, path)
        print(
            name,
            group + 1,
            idx + 1,
            "g1, forecast, field, sigma2, grad",
            *[
                round(summary["loss"].get(key, -1), 7)
                for key in ["g1", "reward_forecast", "field", "scale", "head_gradient"]
            ],
            round(summary["seconds"], 1),
            round(time.monotonic() - tic, 1),
            round(summary["peak"] / 1e9, 3),
            flush=True,
        )
        trace_time = time.monotonic()
    print("finish", name, len(lines), brief(engine))
    return engine, lines


def smoke():
    if GPU:
        torch.cuda.set_per_process_memory_fraction(0.18)
    # No parent is modified. A separate optimizer state and training game are reloaded.
    import tempfile

    with tempfile.TemporaryDirectory(dir=RUN) as tmp:
        label = str(Path(tmp) / "resume")
        spec = dict(
            conditions=["poor"], shards=[10], groups=2, batch=2, micro=2, frames=24, length=12, order=502
        )
        engine, a = run(Arm("test"), spec, label, keep=[1])
        ref = brief(engine)
        del engine
        root = Path(label + "-test")
        (root / "end-1.pt").replace(root / "latest.pt")
        other, b = run(Arm("test"), spec, label)
        diff = max(abs(v - b[-1]["loss"][k]) for k, v in a[-1]["loss"].items())
        result = dict(unchanged=ref == brief(other), diff=diff, first=a[-1], second=b[-1])
        del other
        measured, notes = run(Arm("test"), dict(spec, measure=True), label + "-measured")
        result.update(
            monitor=ref == brief(measured),
            angle=notes[0]["credits"],
            gap_measured=max(abs(v - notes[-1]["loss"][k]) for k, v in a[-1]["loss"].items()),
        )
        print(
            "Reproduction", result["unchanged"], result["monitor"], diff, result["gap_measured"], flush=True
        )
        save("resume_" + C.DEV.type, result)
        assert result["angle"] and result["gap_measured"] < 1e-4
        assert diff < 0.0001


if __name__ == "__main__":
    if sys.argv[1] == "resume":
        smoke()
    else:
        cfg = json.loads((HERE / sys.argv[1]).read_text())
        arm = Arm(name=sys.argv[2], **{**cfg["base"], **cfg["arms"][sys.argv[2]]})
        run(
            arm,
            cfg["spec"],
            cfg["label"],
            None if len(sys.argv) < 4 else int(sys.argv[3]),
            cfg.get("keep", []),
        )
