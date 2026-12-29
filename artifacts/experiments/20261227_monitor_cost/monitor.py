"""Score and price independent, identically selected monitor windows.

The published trainer is never edited. CPU tests use short real tapes and
an independent formula for the previously CUDA-only spatial reduction.
"""

import sys, time, json, hashlib, contextlib
from dataclasses import replace
from common import M, TR, D, BASE, torch, bench, patch, np, load, install, MODE, save
import independent as I


def tiny(eps):
    small = [v for v in eps if not v.world and v.T >= 90]
    regular = [replace(e, T=t) for e, t in zip(small, [7, 52, 70, 81], strict=False)]
    pers = [v for v in eps if v.world]
    worlds = [[pers[j] for j in w] for w in D.worlds(pers) if len(w) >= 2]
    games = []
    for a, world in enumerate(worlds[:3]):
        games.extend(replace(e, T=min(e.T, limit)) for e, limit in zip(world, (27 + a * 3, 47 + a * 9)))
    assert len(games) == 6 and len(D.worlds(regular)) == 4
    return regular + games


def information(r):
    return {k: float(r[k]) for k in ("g1", "periphery_effective_rank", "windows")}


def describe(new, ref, m, N):
    # The number of calls is intentionally different. Match the ordered
    # list of individual windows after flattening the CPU or GPU batches.
    a, b = (np.concatenate(q).astype(float) for q in (new, ref))
    assert a.shape == b.shape and a.shape[1] == 8
    delta = a - b
    assert np.isfinite(delta).all()
    out = dict(
        total=len(a),
        max_abs=np.abs(delta).max(),
        bias=delta.mean(),
        corr=np.corrcoef(a.flatten(), b.flatten())[0, 1],
        overall=m["g1"] / N["g1"] - 1,
        exposure=m["windows"] == N["windows"],
        raw_token_max_difference=max(
            abs(v - N["raw_token_statistics"][k][z])
            for k, u in m["raw_token_statistics"].items()
            for z, v in u.items()
        ),
        detail={},
    )
    for name, v in m["corpora"].items():
        r = N["corpora"][name]
        assert v["levels"] == r["levels"] and v["windows"] == r["windows"]
        level = np.asarray(v["g1_by_level"]) / np.asarray(r["g1_by_level"]) - 1
        out["detail"][name] = dict(
            mean=v["g1"] / r["g1"] - 1,
            level=level,
            effective=v["periphery_effective_rank"] / r["periphery_effective_rank"] - 1,
        )
    out["ok"] = bool(
        out["exposure"]
        and out["raw_token_max_difference"] < 1e-8
        and out["corr"] > 0.999
        and abs(out["overall"]) < 0.001
        and all(abs(q["mean"]) < 0.001 and abs(q["level"]).max() < 0.005 for q in out["detail"].values())
    )
    return out


class Audit:
    def __init__(self, cpu):
        self.values = []
        self.check = cpu
        self.moments = []
        self.noises = []
        self.raw = M.shortcut_loss
        self.ctx = M.context_noise

    def __call__(self, *args, **kw):
        out = self.raw(*args, **kw)
        self.values.append(out[:, -1].reshape(-1, 8).detach().float().cpu().numpy())
        if self.check:
            x0 = args[1]
            noise = args[-2]
            assert len(x0) == len(noise) == 3
            for j in range(0, len(x0[0]), 8):
                h = hashlib.sha256()
                for item in [*x0, *noise, args[2], args[4], args[5], args[6], args[7]]:
                    h.update(item[j : j + 8].float().cpu().contiguous().numpy().tobytes())
                self.moments.append(h.hexdigest())
        return out

    def noise(self, parts, tau, gen):
        v = self.ctx(parts, tau, gen)
        if self.check:
            h = hashlib.sha256()
            for z in v:
                h.update(z.float().cpu().contiguous().numpy().tobytes())
            self.noises.append(h.hexdigest())
        return v


def run_one(m, cfg, eps, mode, cap=None):
    dev = next(m.parameters()).device
    cpu = dev.type == "cpu"
    plain = Audit(cpu)
    k = mode.split(":")
    work = None

    def sync():
        if not cpu:
            torch.cuda.synchronize()

    if not cpu:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    with contextlib.ExitStack() as group:
        if k[0] == "history":
            work = I.Histories(int(k[1]), int(k[2]))
            group.enter_context(patch.object(TR, "_read", work))
        if k[0] == "targets":
            group.enter_context(patch.object(TR, "_read", bench.install_batch()))
        if k[0] != "base":
            group.enter_context(patch.object(M.PlaceStore, "rekey", bench.reference_rekeys(M.PlaceStore.rekey)))
        group.enter_context(patch.object(M, "shortcut_loss", plain))
        if cpu:
            group.enter_context(patch.object(M, "context_noise", plain.noise))
        sync()
        t0 = time.monotonic()
        before = torch.get_rng_state() if cpu else torch.cuda.get_rng_state()
        rep = TR.monitor(m, cfg, eps, cap)
        sync()
        elapsed = time.monotonic() - t0
        after = torch.get_rng_state() if cpu else torch.cuda.get_rng_state()
        assert torch.equal(before, after)
    if work:
        values = work.windows
    else:
        # The target-only speed method groups by length without changing
        # the returned order. The tap above sees work order. Recover actual
        # original order by matching the independent input signatures on CPU.
        values = plain.values
    return (
        values,
        plain,
        dict(mode=mode, seconds=elapsed, peak=0 if cpu else torch.cuda.max_memory_allocated() / 2**30, metrics=rep),
    )


def measure(dev, age=2, options=None):
    cpu = dev == "cpu"
    m, cfg, ck = load(age, dev)
    split = D.load_split(cfg)
    eps = split["monitor"]
    if cpu:
        eps = tiny(eps)
    options = options or ["base", "history:2:4", "history:4:8"]
    assert options[0] == "base"
    out = []
    print("monitor", dev, "episodes", len(eps), flush=True)
    with contextlib.nullcontext() if cpu else install(MODE):
        for mode in options:
            y, t, d = run_one(m, cfg, eps, mode, 10 if cpu else None)
            if mode == "base":
                ref = y
                proof = t
                base = d["metrics"]
                if not cpu:
                    recorded = [
                        json.loads(q)["monitor"]
                        for q in (BASE / "log.jsonl").read_text().splitlines()
                        if '"monitor":' in q
                    ][-1]
                    d["vs_recorded"] = base["g1"] / recorded["g1"] - 1
                    assert abs(d["vs_recorded"]) < 0.0001
            if cpu:
                assert sorted(t.moments) == sorted(proof.moments) and sorted(t.noises) == sorted(proof.noises)
                d["same_test_draws"] = len(t.moments)
                d["same_history_draws"] = len(t.noises)
            d["comparison"] = describe(y, ref, d["metrics"], base)
            print(
                dev,
                mode,
                round(d["seconds"], 3),
                d["comparison"]["ok"],
                d["comparison"]["overall"],
                d["comparison"]["corr"],
                round(d["peak"], 3),
                flush=True,
            )
            out.append(d)
            save(f"monitor_{dev}_{age}", out)
    if cpu:
        assert not torch.cuda.is_initialized()
    assert all(q["comparison"]["ok"] for q in out)


if __name__ == "__main__":
    if sys.argv[1] == "cpu":
        measure("cpu", int(sys.argv[2]))
    else:
        measure("cuda", 10, sys.argv[2:] or None)
