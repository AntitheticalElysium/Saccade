"""Read each of the six SSM matrices at the same pre-command moment as the previous public read."""

import json, sys, time, gc
from pathlib import Path
from contextlib import contextmanager
from base30 import C, D, R, E, TR, M, B, torch, np, save, sha, RUN, OLD, HERE, check, GPU
import curve29 as Q
import evidence29 as I

MODES = ("clean", "good", "poor")
SETS = (*range(10, 21), *range(2, 6))
DATES = tuple(range(256, 961, 64))


def rotate(x, phase):
    width = phase.shape[-1] * 2
    return torch.cat([M.rope(x[..., :width], -phase.unsqueeze(-2)), x[..., width:]], dim=-1)


class Microscope:
    def __init__(self, model, paired=False):
        self.net = model
        self.paired = paired
        self.calls = [0] * 6
        self.length = [0] * 6
        self.rows = [[] for _ in self.length]
        self.maximum = []

    def tap(self, k):
        def record(mod, args, output):
            x, carry, seq, backend = args
            assert backend is None
            self.calls[k] += 1
            # curve29 replays the 'fresh' control first. Only capture the original stream.
            if self.paired and self.calls[k] % 2:
                torch._assert_async((seq[:, 2] != seq[:, 0]).all(), "not a fresh control")
                return
            torch._assert_async((seq[:, 2] == seq[:, 0]).all(), "not the original stream")
            self.length[k] += x.shape[1] // 2
            if self.length[k] not in DATES:
                return
            # The real mixer, stopped before the action. No hook recursion when calling forward().
            y, c = mod.forward(x[:, :-1].contiguous(), carry, seq[:, :-1].contiguous())
            self.maximum.append((output[0][:, :-1].float() - y.float()).abs().max())
            s = rotate(c.ssm, c.angle)
            self.rows[k].append(s)

        return record

    @contextmanager
    def watch(self):
        hooks = [m.register_forward_hook(self.tap(k)) for k, m in enumerate(self.net.belief.mixers)]
        try:
            yield
        finally:
            for h in hooks:
                h.remove()

    def result(self):
        mat = torch.stack([torch.stack(a, 1) for a in self.rows], 2)
        assert mat.shape[2:] == (6, 4, 64, 64)
        gap = torch.stack(self.maximum)
        return mat, float(gap.max())


@torch.no_grad()
def sample(model, head, arm, g, slots, mode, n=960, verify=False):
    tape = C.block([(g, k, mode, 28439) for k in slots], total=n + 1)
    cut = (C.section(tape[0], 0, C.P + n), C.section(tape[1], 0, n), tape[2][:, :n])
    lens = Microscope(model, paired=True)
    with lens.watch():
        hist = Q.without_drawing(model, head, arm, cut, ("fresh",))
    matrices, gap = lens.result()
    device = C.DEV
    t = torch.as_tensor([q for q in DATES if q <= n], device=device)[None].expand(len(slots), -1)
    ix = torch.arange(len(slots), device=device)[:, None]
    lag = torch.tensor(I.LABELS, device=device)
    label = I.targets(tape[2], tape[1]["pose"], ix, t, lag)
    pose = tape[1]["pose"]
    earlier = t[..., None] - lag
    movement = B.rot(
        pose[ix[:, :, None], earlier, :2] - pose[ix, t, :2][:, :, None], -pose[ix, t - 1, 2][:, :, None]
    )
    actual = movement + label
    active = I.center(hist["estimate"][ix, t - 1], pose[ix, t - 1, 2], t - 1)
    h = hist["posterior"][ix, t - 1].float()
    current = hist["post_fresh"][ix, t - 1].float()
    if verify:
        # Disturb the command after the last relevant observation and the whole target, keeping the pre-command state fixed.
        src = tape[0]
        changed = {k: v.clone() for k, v in src.items()}
        changed["action"][:, C.P + n - 1] = (changed["action"][:, C.P + n - 1] + 1) % 6
        changed["frames"][:, C.P + n :] = 0
        lens2 = Microscope(model)
        with lens2.watch():
            y = Q.without_drawing(model, head, arm, (C.section(changed, 0, C.P + n), *cut[1:]))
        other, _ = lens2.result()
        assert torch.equal(matrices, other)
        assert torch.equal(h, y["posterior"][ix, t - 1].float())
        assert not torch.equal(hist["prior"][:, 1:], hist["posterior"][:, 1:])
        # The coordinate change preserves every dot product when a query is rotated into the corresponding frame.
        v = torch.randn(2, 4, 64, 64, device=device)
        phi = torch.randn(2, 4, 16, device=device)
        y = torch.randn(2, 4, 64, 1, device=device)
        p = rotate(v, phi) @ y
        q = v @ rotate(y.mT, -phi).mT
        assert float((p - q).abs().max()) < 0.0001
    # Compression used only for the diagnostic. Never feed rounded states back to the model.
    compressed = matrices.half()
    cast = float((compressed.float() - matrices).norm() / matrices.norm().clamp_min(1.0e-9))
    assert torch.isfinite(compressed).all() and cast < 0.001
    fields = dict(
        carry=compressed,
        h=h,
        current=current,
        active=active.flatten(-2),
        signed=label,
        truth=actual,
        body=movement,
    )
    return {k: x.cpu().numpy() for k, x in fields.items()}, gap, cast


def test():
    assert GPU
    TR.pin_kernels()
    ans = {}
    for arm in ("parent", "direct"):
        model, h, a, ck = E.opened("study.json", arm)
        inputs, gap, cast = sample(model, h, a, 10, [2, 4], "poor", 320, True)
        print(arm, "prefix", gap, "rounding", cast, flush=True)
        assert gap < 0.001
        ans[arm] = dict(ck=ck, largest=gap, rounding=cast)
    save("private_check", dict(checks=ans, source=sha(__file__)))


def collect(name):
    assert GPU
    assert json.loads((HERE / "private_check.json").read_text())["source"] == sha(__file__)
    TR.pin_kernels()
    model, head, arm, digest = E.opened("study.json", name)
    out = RUN / ("private-" + name)
    out.mkdir(exist_ok=True)
    tic = time.monotonic()
    for g in SETS:
        for mode in MODES:
            path = out / f"{g}-{mode}.npz"
            sig = json.dumps(
                dict(
                    model=digest,
                    storage=sha(__file__),
                    eval=E.source(),
                    evidence=sha(I.__file__),
                    name=name,
                    g=g,
                    mode=mode,
                    dates=DATES,
                ),
                sort_keys=True,
            )
            if path.exists():
                with np.load(path) as f:
                    assert str(f["source"]) == sig
                continue
            entries = []
            gaps = []
            for j in range(0, 24, 2):
                check()
                fields, err, cast = sample(model, head, arm, g, [j, j + 1], mode)
                gaps.append([err, cast])
                entries.append(fields)
            peak = np.max(gaps, 0)
            assert peak[0] < 0.001
            values = {k: np.concatenate([w[k] for w in entries]) for k in entries[0]}
            with path.with_suffix(".part").open("wb") as f:
                np.savez(f, **values, source=sig, peak=peak)
            path.with_suffix(".part").replace(path)
            print(g, mode, values["carry"].shape, peak, round(time.monotonic() - tic, 2), flush=True)
            del values, entries
            gc.collect()


if __name__ == "__main__":
    if sys.argv[1] == "test":
        test()
    else:
        collect(sys.argv[1])
