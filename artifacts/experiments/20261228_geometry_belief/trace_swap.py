"""On new pairs, replay a frozen agent. Separate what entered with its old activity, archive or tokens."""

import sys, time, json, copy, hashlib, gc
from unittest.mock import patch
from pathlib import Path
import numpy as np, torch
from hint_cases import ROOT, DATA, FILE, GROUPS
from survey import OUT, PICK
import all_state as Z
import native as N
from native import M, D, TR
import transfer as X

SAVED = DATA / "answers"
SAVED.mkdir(exist_ok=True)


def records(v, dev=False):
    g, j = v["group"], v["slot"]
    fn = (OUT if dev else DATA) / "material" / f"{g}-{j}.npz"
    src = np.load(fn)
    st = json.loads(str(src["stats"]))
    assert st["pose_delta"] == st["worst_factual"] == 0 and "llvmpipe" in st["renderer"]
    keep = np.flatnonzero(np.array(st["qualified"], bool) & np.asarray(v["never"], bool))
    if not len(keep):
        return None
    idx = np.asarray(v["indices"])[keep]
    t = PICK[idx]
    m = int(max(t)) + 1
    if dev:
        reference = N.record(g, j)
    else:
        with patch.object(X, "GROUPS", GROUPS):
            reference = X.observation(X.bench(g)[j])
    original = {k: y[:, :m].clone() for k, y in reference.items()}
    swapped = {k: y.clone() for k, y in original.items()}
    use = src["time"] < m
    swapped["frames"][0, src["time"][use], :, :, :3] = torch.from_numpy(src["image"][use])
    z = np.load(OUT / f"survey{g}.npz")
    i, l = v["i"], v["j"]
    assert not np.isin(z["requested"][j, :m], [i, l]).any()
    assert torch.equal(original["felt"][0, :, 3:], torch.tensor(z["colours"][j, z["requested"][j, :m]]))
    for q in t:
        assert torch.equal(original["frames"][:, q - 64 : q + 1], swapped["frames"][:, q - 64 : q + 1])
    assert all(torch.equal(original[k], swapped[k]) for k in original if k != "frames")
    assert torch.equal(original["frames"][..., 3], swapped["frames"][..., 3])
    mask = z["all_counts"][j, :m][:, [i, l]]
    assert (mask.max(0) >= 25).all()
    last = np.maximum.accumulate(np.where(mask.any(1), np.arange(m), -10000))[t]
    assert np.min(t - last) >= 65
    changes = np.flatnonzero(src["delta"][:m] > 0)
    assert changes[0] < t[0] - 64
    last_difference = changes[np.searchsorted(changes, t, side="right") - 1]
    which = np.stack([z["where"][j, idx, i], z["where"][j, idx, l]], axis=1)
    directions = which / np.linalg.norm(which, axis=-1, keepdims=True).clip(min=1.0e-6)
    assert ((directions[:, 0] * directions[:, 1]).sum(-1) < 0.500001).all()
    audit = dict(
        group=g,
        j=j,
        indices=idx,
        t=t,
        last=last,
        last_change=last_difference,
        i=i,
        l=l,
        bearings=directions,
        orientation=z["pose"][j, t, 2] - z["pose"][j, 0, 2],
    )
    return original, swapped, audit


def sensory(net, c):
    length = c["frames"].size(1)
    bank = []
    embs = []
    h = net.record.zero(1, "cpu")
    for start in range(0, length, 64):
        x = slice(start, start + 64)
        obs = net.perception(c["frames"][:, x], c["fixation"][:, x])
        _, after = net.record.scan(obs.p, c["first"][:, x], h)
        h = after[:, -1].clone()
        bank.append(obs.parts())
        embs.append(net.belief.percept_embed(obs, after))
    return M.Percept(*(torch.cat(a, 1) for a in zip(*bank)), c["fixation"]), torch.cat(embs, 1)


class Pathway:
    def __init__(self, k, book):
        self.net, self.cfg, self.info = N.network(k)
        self.f, self.clear, self.states = Z.hooks(self.net)
        self.k = k
        self.W = {
            name: torch.as_tensor(
                np.concatenate([book[f"{name}{k}_{axis}"] for axis in ("body", "initial")], 1)
            )
            for name in ("mat", "out")
        }

    def project(self, x, kind="mat", rounding=False):
        x = x.flatten(1)
        if rounding:
            x = x.half()
        return (x.double() @ self.W[kind]).numpy().reshape(len(x), 2, 12)

    def full(self, c, ix, select):
        obs, emb = sensory(self.net, c)
        b = self.net.belief
        self.clear()
        stamps = {}
        step = 0

        def hook(_, v, kw):
            nonlocal step
            if step in select:
                stamps[step] = (v, kw)
            step += 1

        ph = b.register_forward_pre_hook(hook, with_kwargs=True)
        try:
            pre, real, store = TR.live(self.net, self.cfg, c, obs, emb, None, gen=None)
        finally:
            ph.remove()
        assert set(stamps) == set(select)
        all = self.states(ix)
        scores = dict(
            mat=self.project(all, rounding=True),
            unrounded=self.project(all),
            out=self.project(real[0, PICK[ix]], "out"),
        )
        if self.k == 5:
            self.clear()
            N.replay(self.net, c, emb)
            scores["nothing"] = self.project(self.states(ix))
        return scores, stamps, all

    def factor(self, prior, alt, ix, between, small, large):
        crossed = np.empty((8, len(ix), 12))
        fresh_gap = []
        for key in np.unique(between):
            use = np.where(between == key)[0]
            steps = ix[use] - (key * 8)
            assert steps.min() >= 0 and steps.max() < 8
            p, q = prior[key], alt[key]
            modules = [p[0], q[0]]
            assert torch.equal(p[0][2], q[0][2]) and torch.equal(p[1]["fresh"], q[1]["fresh"])
            end = 2 * int(PICK[steps].max() + 1)
            # Command tokens coincide. The only permitted change in current sensory features
            # is via S4D. Image equality was checked on the entire relevant part of this block.
            assert torch.equal(p[0][0][:, 1:end:2], q[0][0][:, 1:end:2])
            for arm in range(8):
                x = modules[(arm >> 2) & 1][0]
                base = modules[arm & 1][1]
                past = modules[(arm >> 1) & 1][1][-1]
                self.clear()
                self.net.belief(x, (*base[:-1], past), p[0][2], **p[1])
                all = self.states(steps)
                if arm in (0, 7):
                    gap = float((all - (large if arm else small)[use]).abs().max())
                    assert gap < 1.0e-5, gap
                    fresh_gap.append(gap)
                crossed[arm, use] = self.project(all)[:, 0]
        return crossed, max(fresh_gap)

    @torch.no_grad()
    def ask(self, pack, dev=False):
        a, b, d = pack
        ix = d["indices"]
        blocks = ix // 8
        with patch.object(M.FunctionalMamba3, "forward", self.f):
            left, tape0, first = self.full(a, ix, blocks)
            right, tape1, other = self.full(b, ix, blocks)
            result = {key: np.stack([left[key], right[key]], 0) for key in left}
            if self.k == 5:
                cross, err = self.factor(tape0, tape1, ix, blocks, first, other)
                assert np.allclose(cross[0], result["unrounded"][0, :, 0], atol=1.0e-8)
                assert np.allclose(cross[7], result["unrounded"][1, :, 0], atol=1.0e-8)
                result.update(cross=cross, identity=np.array(err))
            if dev:
                one = np.load(OUT / f"matrix{self.k}" / (str(d["group"]) + "-" + str(d["j"]) + ".npz"))
                earlier = one["pick"][one["owner"][one["ctr"]]][one["never"]]
                assert np.array_equal(earlier, ix)
                real = one["mat"][np.searchsorted(one["pick"], ix)]
                opposite = one["alt_mat"][one["never"]]
                for prev, now in [(real, first), (opposite, other)]:
                    e = abs(now.numpy() - prev.astype("float32"))
                    print(
                        "prefix recovery",
                        self.k,
                        float(e.max()),
                        float((now.half().numpy() == prev).mean()),
                        flush=True,
                    )
                    assert (
                        abs(self.project(now, rounding=True) - self.project(torch.from_numpy(prev))).max()
                        < 0.002
                    )
            return result


def test(stage):
    with np.load(DATA / "ridge.npz") as w:
        nets = {k: Pathway(k, w) for k in (5, 2)}
    tic = time.monotonic()
    manifest = dict(network={str(k): obj.info["model"] for k, obj in nets.items()})
    manifest.update(
        {
            p.name: N.sha(p)
            for p in [
                Path(__file__),
                ROOT / "hint_decoder.py",
                DATA / "ridge.npz",
                ROOT / "all_state.py",
                ROOT / "inside.py",
                FILE,
            ]
        }
    )
    key = json.dumps(manifest, sort_keys=True)
    dev = stage == "check"
    cases = json.loads(((ROOT / "counterfactual.json") if dev else FILE).read_text())["cases"]
    for label, trial in cases.items():
        if dev and label not in ("5-4", "3-4"):
            continue
        source = (OUT if dev else DATA) / "material" / f"{label}.npz"
        if not source.exists() and stage == "available":
            continue
        assert source.exists()
        file = SAVED / f"{label}.npz"
        if file.exists():
            with np.load(file) as old:
                assert str(old["source"]) == key
            continue
        data = records(trial, dev)
        results = {}
        if data is not None:
            for k, z in nets.items():
                results.update({f"s{k}_{n}": q for n, q in z.ask(data, dev).items()})
            results.update(data[-1])
        with file.with_suffix(".part").open("wb") as h:
            np.savez(h, source=key, **results)
        file.with_suffix(".part").replace(file)
        D.shard.cache_clear()
        print(label, len(results.get("t", ())), round(time.monotonic() - tic, 2), flush=True)
        gc.collect()


if __name__ == "__main__":
    assert sys.argv[1] in ("check", "available", "all")
    test(sys.argv[1])
