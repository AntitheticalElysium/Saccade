"""Single GPU. Stream groups, clock, noise, switches and update exposure match in each arm."""

from joint import *
from pathlib import Path


def plan():
    ids = np.random.default_rng(481402).permutation(np.arange(28 * 24, 37 * 24)).reshape(-1, 4)
    p = []
    for i, x in enumerate(ids):
        t = 0
        while t < 768:
            l = 64 if len(p) < 332 else 256
            p.append((i, tuple(int(a) for a in x), t, l))
            t += l
        assert t == 768
    assert len(p) == 411 and p[332][2:] == (512, 256)
    return p


def partition(st):
    return [
        NS(
            db=st.db.cut(i),
            cache=st.cache[i : i + 1].clone(),
            record=st.record[i : i + 1].clone(),
            carry=M.carry_rows(st.carry, [i]),
        )
        for i in range(len(st.db.ids))
    ]


def schedule(opt, k, n):
    for group in opt.param_groups:
        if group.get("new"):
            frac = max(k - 24, 0) / max(1, n - 25)
            group["lr"] = 1.5e-4 * min(1.0, (k + 1) / 24) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * frac)))
        else:
            group["lr"] = group["lr_scale"] * 1.0e-5


def run(arm):
    folder = RUN / arm
    folder.mkdir(exist_ok=True)
    spec = plan()
    final = folder / "final.pt"
    if final.exists():
        assert torch.load(final, map_location="cpu", mmap=True, weights_only=False)["k"] == len(spec)
        return
    resume = folder / "progress.pt"
    if resume.exists():
        m, opt, states, start = restore(resume, 4)
    else:
        m, opt = load(arm, 4)
        start = 0
        states = []
    log = folder / "trace.jsonl"
    if start > 0:
        keep = [
            json.loads(line)
            for line in log.read_text().splitlines()
            if line.startswith("{") and line.endswith("}") and json.loads(line)["update"] <= start
        ]
        assert len(keep) == start
        log.write_text("".join(json.dumps(x) + "\n" for x in keep))
    then = time.monotonic()
    with open(log, "a" if start else "w", buffering=1) as f:
        for k in range(start, len(spec)):
            group, ids, t, L = spec[k]
            if t == 0 or k == start:
                guard()
                all_lanes = [lane(*divmod(j, 24), n=768) for j in ids]
            if t == 0:
                states = [newstate(m, ids)]
            if L == 256 and len(states) == 1:
                states = partition(states[0])
            groups = [all_lanes] if L == 64 else [[z] for z in all_lanes]
            assert all(st.db.t == t for st in states)
            schedule(opt, k, len(spec))
            if arm == "steady":
                for param_group in opt.param_groups:
                    param_group["lr"] *= 0.25
            tic = time.monotonic()
            trial = update(m, opt, states, groups, L, k, k % 10 == 0 or k in (0, 1, 332, len(spec) - 1))
            s = time.monotonic()
            row = dict(
                update=k + 1,
                group=group,
                ids=ids,
                t=t,
                L=L,
                dt=s - tic,
                active=s - then,
                lr=opt.param_groups[-1]["lr"],
                peak=torch.cuda.max_memory_allocated() / 2**30,
                **trial,
            )
            if trial["branches"]:
                names = ["belief.mixers.0", "belief.mixers.4", "denoiser.blocks.2"]
                if arm != "belief":
                    names += ["visual.query", "visual.key", "visual.output", "denoiser.place.stores.0.phi_v"]
                if arm != "space":
                    names += ["assoc.query", "assoc.key", "assoc.value", "assoc.read"]
                if arm == "scaffold":
                    names += ["assoc.extra"]
                for name in names:
                    assert trial["branches"].get(name, 0) > 0, (arm, k, name)
            f.write(json.dumps(row, allow_nan=False) + "\n")
            if k < 3 or k % 10 == 9 or k in (331, 332, len(spec) - 1):
                print(
                    arm,
                    k + 1,
                    ids,
                    t,
                    L,
                    round(s - tic, 2),
                    round(s - then, 1),
                    round(row["peak"], 2),
                    round(row["losses"]["g1"], 6),
                    round(row["losses"]["reward_forecast_1"], 6),
                    flush=True,
                )
            if k + 1 == 332:
                save(folder / "switch.pt", m, opt, states, k + 1)
            if (k + 1) % 48 == 0 or k + 1 == 332:
                save(resume, m, opt, states, k + 1)
        save(final, m, opt, states, len(spec))
        print("complete", arm, time.monotonic() - then, flush=True)


if __name__ == "__main__":
    setup()
    # Keep the original five runs reproducible. For a new run fix the kernel profile from
    # its first update. Never claim bitwise replay for an earlier unrecorded autotune profile.
    args = sys.argv[1:]
    if "--fixed-kernels" in args:
        from importlib import import_module

        args.remove("--fixed-kernels")
        profile = import_module("artifacts.experiments.20261221_phase5.replay").fix()
        for arm in args or ARMS:
            marker = RUN / arm / "tuning.json"
            if marker.exists():
                assert json.loads(marker.read_text()) == profile
            else:
                if (marker.parent / "progress.pt").exists() or (marker.parent / "final.pt").exists():
                    raise RuntimeError("use a fresh arm directory for the fixed kernel profile")
                marker.parent.mkdir(exist_ok=True)
                marker.write_text(json.dumps(profile, indent=1) + "\n")
    else:
        for arm in args or ARMS:
            if (RUN / arm / "tuning.json").exists():
                raise RuntimeError("resume this arm with --fixed-kernels")
    for arm in args or ARMS:
        run(arm)
        gc.collect()
        torch.cuda.empty_cache()
