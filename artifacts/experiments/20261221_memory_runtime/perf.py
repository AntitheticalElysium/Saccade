"""GPU operator accounting, different process from the speed runs."""

from bench import *
from collections import Counter


def report(step, tag):
    out = Counter()
    with torch.autograd.profiler.profile(use_device="cuda") as prof:
        step()
    events = prof.key_averages()
    for row in events:
        if row.self_device_time_total > 0:
            out[row.key] += row.self_device_time_total / 1e3
    print(tag, "TOTAL", sum(out.values()), out.most_common(12), flush=True)
    save(tag, dict(out))


def trial():
    start()
    if len(sys.argv) > 1:
        import optimize

        optimize.install(sys.argv[1])
    with tempfile.TemporaryDirectory(dir=cache) as d:
        ctx = make(Path(d), 16, NS())
        xs = list(np.random.default_rng(48404).permutation(np.arange(28 * 24, 37 * 24))[:16])
        prepare(ctx, xs, 2, 256)
        for i in range(3):
            print("warm", i, train(ctx, 64, i, "ramp")["total"], flush=True)
        report(lambda: train(ctx, 64, 3, "ramp"), "operations" + ("2" if len(sys.argv) > 1 else ""))


if __name__ == "__main__":
    trial()
