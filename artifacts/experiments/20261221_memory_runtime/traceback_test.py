"""Newly rendered factual histories. Isolate influence of writing from a memory-conditioned pass."""

from assay import *
import assay as A


class Intervened(Live):
    control = "none"

    def __call__(self, i, x):
        s = i // 2
        if self.control == "none":
            if i % 2 == 0:
                old = self.n - self.new
                v = self.mem.value(s, x[:, -self.new :, : M.NT].detach(), self.fix[:, -self.new :])
                self.db.rows["sensory"][:, old:, :, s].copy_(
                    v.unflatten(-1, (82, 16))[:, :, self.head.slots].half()
                )
                if s == 0:
                    self.db.rows["quality"][:, old:] = self.scale[:, -self.new :].log()
                self.fired.append(s)
            return x
        if self.control == "incorrect":
            if i % 2 == 0:
                m = self.compute(x, s)
                m[:, :, self.head.slots] = m[:, :, self.head.slots].roll(N // 2, 2)
                self.reads[s] = m
            return self.mem.inject(i, x, self.reads[s])
        return super().__call__(i, x)


def fresh(w, x, entry):
    omit = entry["t"][entry["world"] == w]
    times = np.arange(x.n)
    allowed = (times - x.ix.first >= 8) & ~x.z["done"] & ~np.isin(times, omit)
    t = np.random.default_rng(245815 + w).choice(times[allowed], 32, replace=False)
    return dict(world=np.full(32, w), t=t, cell=np.full(32, -1), truth=np.zeros(32, dtype=int))


def extra(m, x, o, sw, read, how):
    return np.concatenate(
        [
            score(m, x, o, {k: v[ix : ix + 8] for k, v in sw.items()}, read, how)[:, 2]
            for ix in range(0, 32, 8)
        ]
    )


@torch.no_grad()
def run():
    start()
    read = panel.judge.load_reader(panel.judge.READER, encode.CK, dev)
    entry = dict(np.load(ROOT / "cases.npz"))
    raw = torch.load(cache / "ramp/final.pt", weights_only=False, mmap=True, map_location="cpu")
    m, _ = load("joint", 4, raw, training=False)
    m.requires_grad_(False)
    original = torch.load(cache / "reference/final.pt", map_location="cpu", mmap=True, weights_only=False)
    ref, _ = load("joint", 4, original, training=False)
    ref.requires_grad_(False)
    path = cache / "trace"
    path.mkdir(exist_ok=True)
    tic = time.monotonic()
    for w in range(216, 312):
        dest = path / f"{w}.npz"
        if dest.exists():
            continue
        g, j = divmod(w, 24)
        x = fixed_lane(g, j, panel.HIST)
        # Recreate exactly the sensory and belief columns, without a measurement pass.
        live = panel.history(m, [x], visual=False, L=256)
        r = live.db.rows
        r["sensory"] = torch.zeros(1, x.n, N, 4, 16, device=dev, dtype=torch.float16)
        keys = []
        for t in range(0, x.n, 256):
            c, per = panel.data([x], t, min(256, x.n - t))
            with T.autocast(dev, m.cfg):
                keys.append(m.visual.key_at(per, c).half())
        r["visual_key"] = torch.cat(keys, 1)
        sw = fresh(w, x, entry)
        answers = {"time": sw["t"]}
        for mode in ("none", "incorrect", "intact"):
            A.Live = Intervened
            Intervened.control = mode
            cur, _ = A.replay(m, x, live)
            A.Live = Live
            answers[mode] = score(m, x, cur, entry, read, "projection")
            answers["extra_" + mode] = extra(m, x, cur, sw, read, "projection")
            if mode == "intact":
                saved = np.load(cache / "eval/ramp" / f"{w}.npz")["scored"]
                np.testing.assert_array_equal(answers[mode], saved)
                linear = m.visual.clock[0]
                base = linear.weight.detach().clone()
                bias = linear.bias.detach().clone()
                linear.bias.add_(math.log(50.0) * linear.weight[:, 0])
                linear.weight[:, 0].zero_()
                answers["fixed_age"] = score(m, x, cur, entry, read, "projection")
                linear.weight.copy_(base)
                linear.bias.copy_(bias)
            del cur
        baseline = panel.history(ref, [x], visual=True, L=256)
        answers["extra_reference"] = extra(ref, x, baseline, sw, read, "reference")
        del baseline
        np.savez_compressed(dest, **answers)
        if w % 4 == 0:
            print("trace", w, round(time.monotonic() - tic, 2), flush=True)
    grade()


def grade():
    case = np.load(ROOT / "cases.npz")
    x = [dict(np.load(cache / "trace" / f"{w}.npz")) for w in range(216, 312)]
    d = {k: np.concatenate([r[k] for r in x]).astype(float) for k in x[0]}
    tab = {}
    ws = units(96)
    for mode in ["none", "incorrect", "fixed_age"]:
        tab[mode] = {}
        for tag in ("change", "occluded", "stable", "ordinary", "sleep"):
            sel = case["kind"] == tag
            ids = case["world"][sel] - 216
            mean = lambda a: np.bincount(ids, weights=a, minlength=96)
            c = mean(np.ones(len(ids)))
            a = d[mode][sel]
            b = d["intact"][sel]
            num = mean((a - b)[:, 0])
            effect = avg(num, c, ws)
            k = 2 if tag in ("sleep", "ordinary") else 1
            cur, old = mean(a[:, k]), mean(b[:, k])
            tab[mode][tag] = dict(
                response=effect,
                relative_error=cur.sum() / old.sum() - 1,
                err_ci=np.percentile((ws @ cur) / (ws @ old) - 1, [2.5, 97.5]),
                n=len(ids),
            )
        print(mode, tab[mode]["change"])
    tab["extra"] = {}
    for a, b in [("intact", "reference"), ("none", "intact"), ("incorrect", "intact")]:
        first = d["extra_" + a].reshape(96, 32).mean(1)
        second = d["extra_" + b].reshape(96, 32).mean(1)
        tab["extra"][a + "-vs-" + b] = dict(
            means=[first.mean(), second.mean()],
            delta=first.mean() / second.mean() - 1,
            ci=np.percentile((ws @ first) / (ws @ second) - 1, [2.5, 97.5]),
        )
    print(tab["extra"])
    save("trace", tab)
    np.savez_compressed(here / "trace.npz", **d)


if __name__ == "__main__":
    run()
