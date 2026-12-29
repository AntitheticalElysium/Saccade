"""Auxiliary motion-only readings on TRAIN 20. Verify that omitting draws leaves all belief variables alone."""

from base29 import TR, GPU, HERE, RUN, torch, np, save, sha, replacement
import core29 as C
import read29 as R
import evaluate29 as E
import time, sys, gc, json
from sharing29 import check

observe = replacement(
    R.make_visible,
    [
        (
            "read = model.denoiser.place.run(mem, z, c, P, post, paid)",
            "model.denoiser.place.run(mem, z, c, P, post, paid, reads=False)",
        ),
        ("slices = take(model, c, mem, percept.parts(), memory, mem, read, code, noise)", "slices = None"),
    ],
)


@torch.no_grad()
def without_drawing(model, head, arm, data, interventions=()):
    n, t = data[1]["pose"].shape[:2]
    gen = torch.Generator(device=C.DEV).manual_seed(1471)
    state = C.zeros(n, t, model, C.DEV)
    chunks = []
    for a in range(0, t, 64):
        mem, hold, cache, r, s = state
        l = min(t - a, 64)
        c = C.section(data[0], a, a + l + C.P)
        state, x, _ = observe(
            model, c, r, cache, head, hold, s, data, arm, mem, a, l, "full", gen, interventions
        )
        chunks.append(x)
    out = {k: torch.cat([v[k] for v in chunks], 1) for k in chunks[0]}
    out["prefix"] = out["noise"].cumsum(1)
    return out


@torch.no_grad()
def test():
    if GPU:
        TR.pin_kernels()
    net, cfg, _ = C.constants(112)
    arm = C.Arm("test")
    head = C.frame29.Estimate("active", power=arm.power).to(C.DEV)
    for m in [head.listen, head.change[-1], head.mass[-1]]:
        torch.nn.init.normal_(m.weight, std=0.02)
    data = C.block([(10, 3, "good", 28439), (10, 6, "poor", 28439)], total=148)
    x = without_drawing(net, head, arm, data)
    ref = R.replay(net, head, arm, data, torch.tensor([[34, 72, 122], [44, 70, 142]]))[2]
    error = {k: float((x[k].float() - v.float()).abs().max()) for k, v in ref.items()}
    assert max(error.values()) < 1.0e-5, error
    print(error)
    save("without_" + C.DEV.type, error)


@torch.no_grad()
def run(config, agent):
    if GPU:
        TR.pin_kernels()
    what = {}
    label = json.loads((HERE / config).read_text())
    for step in (40, 80, 120):
        check()
        model, head, arm, identity = E.opened(config, agent, step if step != 120 else None)
        tic = time.monotonic()
        report = what[step] = dict(weights=identity)
        for mode in ("good", "poor", "clean"):
            counts = []
            for j in range(0, 24, 4):
                check()
                data = C.block([(20, k, mode, 28439) for k in range(j, j + 4)], total=960)
                hist = without_drawing(model, head, arm, data)
                a = C.B.Update(
                    torch.cat([hist["field"], hist["estimate"][:, -1:]], 1),
                    hist["prefix"],
                    0,
                    None,
                    None,
                    hist["noise"],
                )
                nll, delta, target, var, mask = C.B.movement(a, data[1]["pose"], data[-1])
                capture = []
                time_ids = torch.arange(960, device=C.DEV)
                gap = time_ids[:, None] - time_ids[None, :]
                for lo, hi in ((5, 16), (17, 64), (65, 959), (257, 959)):
                    yes = (gap >= lo) & (gap <= hi)
                    error = (delta - target).norm(dim=-1)
                    detail = torch.stack(
                        [
                            target.norm(dim=-1),
                            error,
                            delta.norm(dim=-1),
                            var.sqrt(),
                            (error.square() <= 4 * (np.sqrt(20) - 1) * var).float(),
                        ],
                        -1,
                    )
                    capture.append(detail[:, yes].mean(1))
                counts.append(torch.stack(capture, 1).cpu().numpy())
                del data, hist, a, delta, target, var, mask, detail, capture
            x = np.concatenate(counts)
            report[mode] = dict(mean=x.mean(0), long=x[:, 2])
            print(
                agent,
                step,
                mode,
                "error aggregate",
                np.round(x.mean(0)[:, 1], 5),
                round(time.monotonic() - tic, 1),
                flush=True,
            )
        del model, head
        gc.collect()
        save("curve_" + label["label"] + "_" + agent, what)


if __name__ == "__main__":
    if sys.argv[1] == "check":
        test()
    else:
        run(*sys.argv[1:])
