"""Does each integrated interface implement the same sensor and expression as the isolated test?"""

from base30 import B, C, torch, TR, GPU, np, sha, save, HERE, check
import develop30 as A
import axes30
from contextlib import nullcontext
import gc


@torch.no_grad()
def verify():
    scenarios = {}
    grp = [(10, 7, "poor", 28439), (10, 1, "good", 28439)]
    d = C.block(grp, total=192)
    for key in ("moving", "fixed"):
        check()
        doc, arm, spec = A.settings("frames.json", key)
        e = A.Engine(arm)
        p, h = e.net, e.head
        ref = axes30.Candidate(h.axes, 1381).to(C.DEV)
        begin = A.identity(e)

        def read(p=p, e=e):
            ctx = C.zeros(2, 192, p, C.DEV)
            torch.manual_seed(784)
            _, l = e.forward(ctx, d, 0, 64, 0, np.array([False, False]), backward=False)
            return {tag: float(v) for tag, v in l.items()}

        scores = read()
        assert scores["field"] == 0 and scores["lrms"] == 0
        with torch.random.fork_rng(devices=[0] if GPU else []):
            torch.manual_seed(983)
            for module in (h.listen, h.express, h.inject):
                module.weight.normal_(std=0.018)
            hid = torch.randn(2, 192, 256, device=C.DEV)
        ref.head.load_state_dict(
            {k: v for k, v in h.state_dict().items() if k in ref.head.state_dict()}
        )
        ref.value.load_state_dict(h.value.state_dict())
        ref.inject.load_state_dict(h.inject.state_dict())
        whole = ref.signal(d[1], ref.head.encode(d[1], 0), "normal")
        base = B.initial(2, C.DEV, 8)
        taps = []
        changes = []
        values = []
        for a in range(0, 192, 64):
            old = C.section(d[1], a, a + 64)
            obs = h.encode(old, a)
            out = h.predict(base, old, obs, hid[:, a : a + 64])
            taps.append(obs[-1])
            changes.append(out.z)
            values.append(out.h[:, -64:])
            base = out.after()
        forecast = axes30.export(
            torch.cat(changes, 1),
            torch.arange(192, device=C.DEV),
            d[1]["pose"][..., 2],
            h.power,
            h.axes,
        )
        gap = [
            float((whole - torch.cat(taps, 1)).abs().max()),
            float((forecast - torch.cat(values, 1)).abs().max()),
        ]
        assert max(gap) < 0.0001
        effect = read()
        assert effect["field"] > 0 and effect["lrms"] > 0
        scenarios[key] = dict(
            initial=begin,
            first=scores,
            checks=gap,
            signal=effect["lrms"],
            field=effect["field"],
        )
        print(key, gap, effect["field"], flush=True)
        del p, h, e, ref, read
        gc.collect()
    for field in ("initial", "first"):
        assert scenarios["fixed"][field] == scenarios["moving"][field]
    save(
        "conventions" + ("" if GPU else "_cpu"),
        dict(agents=scenarios, code=sha(HERE / "interface30.py"), proof=sha(__file__)),
    )


if __name__ == "__main__":
    if GPU:
        TR.pin_kernels()
    verify()
