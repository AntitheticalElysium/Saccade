"""Matched inference overhead. Time spent in the calling CPU thread is reported beside wall time."""

from .common import torch, np, log, dump, C, guard
from .dataset import read
from .fit import rebuild, SEEDS
from .sensory import net
import time


@torch.no_grad()
def run():
    guard()
    torch.set_num_threads(1)
    d = read("dev")
    result = dict(
        cpu=next((v.split(":")[1].strip() for v in open("/proc/cpuinfo") if "model name" in v), "unknown"),
        torch_version=str(torch.__version__),
        threads=1,
    )
    for b in [1, 16]:
        actions = d["target"][:b]

        def wrap(m, role):
            inputs = m.inputs(d, torch.arange(b))
            return (lambda: m(inputs, actions if role == "motion" else None).log_softmax(-1)), sum(
                t.numel() for t in m.parameters()
            )

        h = C.prior()
        p = d["p"][:b].float()
        v = d["v"][:b].float()
        cases = {"historical": (lambda: h(p, v, actions), sum(t.numel() for t in h.parameters()))}
        for role, names in [
            ("motion", ["perception", "belief", "post", "postcmd", "world", "joint", "fusion"]),
            ("motor", ["belief", "raw", "empty", "world", "direct"]),
        ]:
            for name in names:
                cases[role + "_" + name] = wrap(rebuild(role, name, SEEDS[0]), role)
        cases["motion_retina"] = wrap(net(SEEDS[0]), "motion")
        measured = {k: [] for k in cases}
        gen = np.random.default_rng(16004)
        for r in range(40):
            for k in gen.permutation(list(cases)):
                f, _ = cases[k]
                a = time.perf_counter_ns()
                start = time.thread_time_ns()
                for _ in range(8):
                    f()
                stop = time.thread_time_ns()
                wall = time.perf_counter_ns() - a
                if r >= 5:
                    measured[k].append([(stop - start) / 8000, wall / 8000])
        result[b] = {
            k: dict(
                parameters=cases[k][1],
                median_cpu_us=float(np.median(v, axis=0)[0]),
                median_wall_us=float(np.median(v, axis=0)[1]),
                p10_p90_us=np.quantile(v, [0.1, 0.9], axis=0)[:, 0],
            )
            for k, v in measured.items()
        }
        log(b, [(k, int(v["median_cpu_us"])) for k, v in result[b].items()])
    dump("benchmark", result)


if __name__ == "__main__":
    run()
