"""Paired AP1 updates. All full-model comparisons start at the same Phase 5 endpoint."""

from live import *
from importlib import import_module

protocol = import_module("artifacts.experiments.20261221_phase5.fit")


def run(kind):
    assert kind in ("reference", "ramp")
    folder = cache / kind
    folder.mkdir(exist_ok=True)
    final = folder / "final.pt"
    if final.exists():
        return
    progress = folder / "progress.pt"
    if progress.exists():
        m, opt, states, first = restore(progress, 4)
    else:
        raw = torch.load(RUN / "joint/final.pt", map_location="cpu", mmap=True, weights_only=False)
        m, opt = load("joint", 4, resume=raw)
        states = []
        first = 0
        del raw

    def learner(m, lanes, st, L, boot, iteration):
        return trainstep(m, lanes, st, L, boot, iteration, kind)

    J.forward = learner
    tic = time.monotonic()
    spec = protocol.plan()
    logs = folder / "loss.jsonl"
    previous = [] if first == 0 else logs.read_text().splitlines()[:first]
    logs.write_text("".join(z + "\n" for z in previous))
    with open(logs, "a", buffering=1) as h:
        for k in range(first, len(spec)):
            group, ids, t, L = spec[k]
            if k == first or t == 0:
                xs = [fixed_lane(*divmod(j, 24), n=768) for j in ids]
                guard()
            if t == 0:
                states = [newstate(m, ids)]
            if L == 256 and len(states) == 1:
                states = protocol.partition(states[0])
            groups = [xs] if L == 64 else [[x] for x in xs]
            assert all(st.db.t == t for st in states)
            protocol.schedule(opt, k, len(spec))
            for ag in opt.param_groups:
                ag["lr"] *= 0.25
            t0 = time.monotonic()
            rec = update(m, opt, states, groups, L, k, k % 50 == 0 or k == 410)
            duration = time.monotonic() - t0
            if rec["branches"]:
                for name in [
                    "visual.key",
                    "visual.query",
                    "visual.clock",
                    "visual.output",
                    "assoc.value",
                    "denoiser.place.stores.0.phi_v",
                ]:
                    assert rec["branches"][name] > 0, name
            row = dict(
                update=k + 1,
                t=t,
                L=L,
                ids=ids,
                seconds=duration,
                peak=torch.cuda.max_memory_allocated() / 2**30,
                **rec,
            )
            h.write(json.dumps(row, allow_nan=False) + "\n")
            if k in (0, 1, 2, 331, 332, 410) or k % 20 == 19:
                print(
                    kind,
                    k + 1,
                    round(duration, 3),
                    round(time.monotonic() - tic, 2),
                    round(row["peak"], 2),
                    round(row["losses"]["g1"], 7),
                    flush=True,
                )
            if (k + 1) % 64 == 0 or k + 1 == 332:
                save_checkpoint(progress, m, opt, states, k + 1)
        save_checkpoint(final, m, opt, states, 411)


def save_checkpoint(path, m, opt, states, k):
    J.save(path, m, opt, states, k)


if __name__ == "__main__":
    start()
    for arm in sys.argv[1:]:
        run(arm)
        gc.collect()
        torch.cuda.empty_cache()
