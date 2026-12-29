"""Measure intrinsic SISO persistence and verify it against an actual frozen-input state disturbance."""

from contextlib import contextmanager
from base30 import torch, np, M, B, D, C, F, E, TR, HERE, OLD, RUN, save, sha, check, GPU
import curve29 as Q
import sys, time, json
from mamba_ssm.modules.mamba3 import heavy_tail_activation
import torch.nn.functional as fn

DELAY = (1, 4, 16, 64, 128, 256, 512, 768)


def transition(c, raw):
    # Last projections give the per-token step, generator, trapezoid weight and angular rate.
    offset = 2 * (c.d_inner + c.d_state * c.num_bc_heads)
    dt, alpha, _, _ = raw[..., offset:].split([c.nheads, c.nheads, c.nheads, c.num_rope_angles], -1)
    return torch.clamp(-heavy_tail_activation(alpha.float()), max=-c.A_floor) * fn.softplus(
        dt + c.dt_bias
    )


class Trace:
    def __init__(self, model, test):
        self.model = model
        self.test = test
        self.mixers = model.belief.mixers
        self.frozen = [[] for m in self.mixers]
        self.logs = [[] for m in self.mixers]

    @contextmanager
    def use(self):
        hooks = []
        for i, m in enumerate(self.mixers):
            hooks.append(
                m.core.in_proj.register_forward_hook(
                    lambda layer, x, y, i=i, c=m.core: self.logs[i].append(transition(c, y))
                )
            )
            if self.test:
                hooks.append(
                    m.register_forward_pre_hook(
                        lambda mod, tensors, i=i: self.frozen[i].append((tensors[0], tensors[1]))
                    )
                )
        try:
            yield
        finally:
            for h in hooks:
                h.remove()


def integrity(measure):
    differences = []
    with TR.autocast(C.DEV, measure.model.cfg):
        for layer, mod in enumerate(measure.mixers):
            inputs = measure.frozen[layer]
            prior = inputs[1][1]
            g = torch.Generator(device=C.DEV).manual_seed(30 + layer)
            noise = torch.randn(prior.ssm.shape, generator=g, device=C.DEV)
            actual = prior
            put = M.Mamba3Carry(prior.angle, prior.ssm + noise, prior.k, prior.v)
            total = torch.zeros(noise.shape[:2], device=C.DEV)
            for i in range(1, 5):
                x = inputs[i][0]
                actual = mod(x, actual, None, "contiguous")[1]
                put = mod(x, put, None, "contiguous")[1]
                total += measure.logs[layer][i].sum(1)
                frac = (put.ssm - actual.ssm).norm(dim=(-2, -1)) / noise.norm(dim=(-2, -1))
                assert torch.equal(put.angle, actual.angle)
                err = float((frac - total.exp()).abs().max())
                differences.append(err)
    print("actual vs predicted fraction", max(differences), flush=True)
    assert max(differences) < 0.001
    return max(differences)


@torch.no_grad()
def run(config, arm):
    assert GPU
    TR.pin_kernels()
    if config == "study":
        loader = E.opened
    else:
        import develop30 as A

        loader = A.model
    model, h, treatment, ck = loader(config + ".json", arm)
    start = time.monotonic()
    report = dict(model=ck, source=sha(__file__))
    for mode in ("good", "poor", "clean"):
        traces = []
        for j in range(0, 24, 4):
            check()
            test = mode == "good" and j == 0
            inputs = C.block([(20, k, mode, 28439) for k in range(j, j + 4)], total=960)
            measure = Trace(model, test)
            with measure.use():
                Q.without_drawing(model, h, treatment, inputs)
            if test:
                report["verified"] = integrity(measure)
            rates = torch.stack([torch.cat(parts, 1) for parts in measure.logs], 2).cpu().numpy()
            assert rates.shape == (4, 1920, 6, 4) and np.max(rates) <= 0
            traces.append(rates)
        x = np.concatenate(traces).astype(float)
        assert np.isfinite(x).all()
        table = report[mode] = {"mean_log_decay_per_observation": x.mean((0, 1)) * 2}
        sums = x.cumsum(1)[:, ::2]
        for lag in DELAY:
            u = np.exp(sums[:, lag:] - sums[:, :-lag])
            high = u.max((2, 3))
            byhead = u.mean((0, 1))
            table[lag] = dict(
                maximum_per_start=high.mean(),
                typical=np.median(u),
                mean=u.mean(),
                heads=byhead,
                strongest_average=byhead.max(),
                above_half=(u >= 0.5).mean(),
                above_tenth=(u >= 0.1).mean(),
            )
        print(
            arm,
            mode,
            round(time.monotonic() - start, 1),
            [
                (d, round(table[d]["maximum_per_start"], 3), round(table[d]["strongest_average"], 3))
                for d in DELAY
            ],
            flush=True,
        )
    save("duration_" + config + "-" + arm, report)


if __name__ == "__main__":
    for name in sys.argv[2:]:
        run(sys.argv[1], name)
