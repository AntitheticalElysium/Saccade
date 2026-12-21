"""Perturb only completed lives. Compare a single causal reminder with normal availability."""

import study as S
from study import torch, np, DEV, P, I, cache, setup, math, Read
from judge_memory import score
import assess


class Access(Read):
    def start(self, m, d, ids):
        x = d.h[ids].to(DEV, dtype=torch.float)
        key = self.key(self.n(x[:, :, 1])).softmax(2)
        q = self.query(self.n(x[:, :, 0])).softmax(2)
        y = d.y[ids]
        l = d.l[ids]
        b, t = y.shape
        ar = torch.arange(t, device=DEV)[None, :].expand_as(y)
        cuts = torch.where(d.first[ids], ar, 0).cummax(1).values
        age = ar - cuts
        end = torch.maximum(ar - 5, cuts)
        prev = torch.arange(b, device=DEV)[:, None]
        prefix = torch.nn.functional.pad(key.double().cumsum(1), (0, 0, 1, 0))
        z = lambda index: (prefix[prev, index] * q).sum(-1, keepdim=True)
        self.frac = (z(cuts) / z(end).clamp_min(1.0e-8)).float()
        self.age = age
        if self.intervention in ("permuted", "later", "earlier"):
            from prior import memory

            rng = np.random.default_rng(2620)
            remap = ar.clone().cpu().numpy()
            for i, seq in enumerate(l.cpu().numpy()):
                for life in np.unique(seq):
                    active = np.flatnonzero(seq == life)
                    remap[i, active] = (
                        rng.permutation(active)
                        if self.intervention == "permuted"
                        else np.roll(active, 1 if self.intervention == "earlier" else -1)
                    )
            idx = torch.as_tensor(remap, device=DEV)
            assert torch.equal(l.gather(1, idx), l)

            def recall(v):
                return memory(q, key, v, l - 1, "address")

            self.change = (recall(y.gather(1, idx)) - recall(y)) * self.frac
        self.t = 0

    def forward(self, m, x, first, y, reward, dead, act, state, mode):
        h = self.n(x[:, :, 0])
        k = self.key(self.n(x[:, :, 1])).softmax(2)
        q = self.query(h).softmax(2)
        v = torch.nn.functional.one_hot(y, 256).float()
        if state is None:
            state = (None, None)
        u, f1 = S.weights(q, k, v, first, state[0], "intact")
        c, f2 = S.weights(q, k, v, first, state[1], "cut")
        sl = slice(self.t, self.t + y.shape[1])
        self.t += y.shape[1]
        age = self.age[:, sl]
        tag = self.intervention
        if tag in ("permuted", "earlier", "later"):
            a = (u + self.change[:, sl]).clamp_min(0.0)
        elif tag == "pulse":
            a = torch.where((age == 0)[..., None], u, c)
        elif tag == "periodic":
            a = torch.where((age % 8 == 0)[..., None], u, c)
        elif tag == "cut":
            a = c
        else:
            a = u
        msg = self.read(torch.cat([h, 16 * ((a + 1.0e-9).sqrt() - math.sqrt(1.0e-9))], 2))
        return 0, msg, (f1, f2)


def grade():
    data = dict(np.load(cache / "pulses.npz"))
    mask = assess.meta()
    age = data.pop("age")
    for lo, hi in ((0, 1), (1, 5), (5, 9), (9, 33), (33, 5000)):
        mask[f"delay_{lo}"] = mask["late"] & (age >= lo) & (age < hi)
    w = np.random.default_rng(53426).multinomial(96, np.full(96, 1 / 96), 10000)
    metrics = {}
    raw = {}
    for a, b in [
        ("intact", "cut"),
        ("pulse", "cut"),
        ("periodic", "cut"),
        ("intact", "permuted"),
        ("intact", "later"),
        ("intact", "earlier"),
    ]:
        key = a + "-" + b
        delta = (data[a] - data[b]).sum(2)
        assert not np.any(delta[mask["early"]])
        metrics[key] = {}
        for name, sel in mask.items():
            item, nums = assess.summary(delta[None], w, sel)
            item["abs_effect"] = float(np.abs(delta[sel]).mean())
            metrics[key][name] = item
            raw[key + "__" + name] = nums
    S.save("timing", metrics)
    np.savez_compressed(S.R / "timing.npz", **raw)


@torch.no_grad()
def main():
    setup()
    m = I.model("control", DEV)
    d = S.dataset(m, 37, 41)
    net = Access("percept").to(DEV).eval()
    net.load_state_dict(torch.load(cache / "percept_53782.pt", map_location=DEV, weights_only=True))
    i = np.arange(5000)[None]
    age = i - np.maximum.accumulate(np.where(d.first.cpu().numpy(), i, 0), 1)
    out = dict(age=age)
    for tag in ["intact", "cut", "pulse", "periodic", "earlier", "later", "permuted"]:
        net.intervention = tag
        out[tag], _ = S.run_epoch(m, net, d)
        if tag in ["intact", "cut"]:
            ref = np.load(cache / "percept_53782.npz")[tag]
            np.testing.assert_allclose(out[tag], ref, rtol=0, atol=1e-5)
        print(tag, float(-out[tag].sum(2).mean()), flush=True)
    np.savez_compressed(cache / "pulses.npz", **out)
    grade()


if __name__ == "__main__":
    main()
